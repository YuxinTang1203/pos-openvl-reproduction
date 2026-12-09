"""Task-independent coordination of physical feedback and RGB recovery in Fusion."""
from functools import wraps
from inspect import signature
from time import monotonic
from contextlib import nullcontext

import cv2
import numpy as np
from .perception_quality import record_observation

from . import sam3_grasp
from .arms import _to_png
from .failure_dependencies import FailureDependencies
from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools
from .interaction_perception import InteractionPerception
from .lift_tracking import verify_after_wrist_shift
from .precision_execution import select_wrist_pose

PROMPT = """
# Interaction recovery
Read interaction_recovery in the cell result. The controller pauses dependent
actions after a failed approach or empty grasp and can gather targeted RGB on
its own. Use the new pixels and the original goal to choose a different feasible
action. interaction_perception reports when a bound target stays or follows the
gripper. The controller can move a wrist for a fresh view when lift evidence is
inconclusive.
When evidence remains unknown, use the receipt to choose what to observe next.
A motion receipt and a gripper reading do not
certify task completion. Acquire fresh evidence of the relation the task
requires before claiming it.
""".strip()


class InteractionReviewRequired(RuntimeError):
    """The preceding physical report invalidated the next commanded action."""


def after_failure(event, method, gripper, close, open_):
    reason = event["reason"]
    if reason == "observation_pose_not_restored":
        return True
    if method == "set_gripper":
        return gripper == close and reason in ("ik_refused_no_execution", "partial_or_unknown_motion")
    return reason in ("empty_grasp", "selected_target_stationary") and gripper != open_


class InteractionRecovery:
    operation_assistance = False
    def __init__(self, kit, phases, *, scene_adaptation=False, operation_assistance=False):
        self.kit = kit
        self.robo = kit.robo
        self.phases = phases
        self.operation_assistance = operation_assistance
        self.dependencies = FailureDependencies()
        self.perception = InteractionPerception(kit, phases, None if operation_assistance else self.resolve_lift_view)
        if operation_assistance:
            self.perception.bind_point_queries(kit.evidence_adapter)
        self.scene = None
        self.adaptation = []
        if scene_adaptation:
            from .scene_adaptation import SceneAdaptation

            self.scene = SceneAdaptation(self)
            self.robo.measure_placed_target = kit._globals["measure_placed_target"] = self.scene.measure_placed_target
            self.robo.feature_alignment_goal = self.scene.feature_alignment_goal
            self.robo.set_next_operation = self.scene.set_next_operation
            self.robo.select_contact = self.scene.select_contact
            self.robo.reserve_clearance = self.scene.reserve_clearance
        self.active_lift_views = 0
        self.latest = None
        self.pending = {}
        self.inspected = set()
        self.last_destination = {}
        self.paused_at = None
        self.running = False
        self.loop = None
        self.precision = None
        for name in ("move_to", "set_gripper"):
            self.instrument(name)

    def instrument(self, name):
        original = getattr(self.robo, name)
        # The precision wrapper accepts contact options beyond the native API.
        contract = signature(original, follow_wrapped=False)

        @wraps(original)
        def checked(*args, **kwargs):
            if not self.running:
                return original(*args, **kwargs)
            bound = contract.bind(*args, **kwargs)
            bound.apply_defaults()
            params = bound.arguments
            arm, grip = params["arm"], params["gripper"]
            earlier = self.pending.get(arm)
            if not self.operation_assistance and earlier and (self.loop is not None or
                            after_failure(earlier, name, grip, self.robo.CLOSE, self.robo.OPEN)):
                self.paused_at = earlier["source"]["call"]
                raise InteractionReviewRequired("A failed approach or grasp invalidated this next action.")
            managed = False
            if self.loop is not None:
                managed = self.loop.before(name, params)
                grip = params["gripper"]
            if (not managed and self.loop is None and self.scene is not None
                    and name == "move_to" and arm in kin.ARMS):
                contact = getattr(self.scene, 'contact_regions', {}).get(arm) if self.operation_assistance else None
                report = (self.scene.prepare_contact(params, contact_region=contact) if contact
                          else self.scene.prepare_contact(params))
                if report is not None:
                    self.adaptation.append(report)
                    self.phases.event("scene_adaptation", report=report)
                    if report["status"] != "contact_updated":
                        raise InteractionReviewRequired("Fresh target geometry is needed before contact.")
                    params["xyz"] = report["after_xyz_m"]
                    managed = True
                elif (report := self.scene.continue_transport(params)) is not None:
                    self.adaptation.append(report)
                    self.phases.event("scene_adaptation", report=report)
                    raise InteractionReviewRequired("Review the changed grasp and continuation before the next action.")
            context = self.perception.before(name, arm, grip)
            if self.loop is not None:
                context = self.loop.closing_context(name, arm, grip, context)
            carried = None
            release_hand = None
            if self.scene is not None and grip == self.robo.OPEN:
                carried = self.perception.carried.get(arm)
                if carried is not None and (name == "set_gripper" or self.loop is not None):
                    release_hand = self.robo.state().arm(arm)
            index = len(self.robo._ledger.records)
            observed_move = self.scene is not None and name == "move_to" and grip != self.robo.OPEN
            closed = self.perception.closed.get(arm) if observed_move else None
            continued = closed and closed[0].target is not None and closed[1] is not False
            inline = observed_move and context is not None and context.target is not None
            closure = (self.scene is not None and name == "set_gripper" and context is not None
                       and context.target is not None)
            authority = (self.precision.authorize_destination() if managed and self.precision is not None
                         else nullcontext())
            # Native actions update the shared object state before after() runs.
            # Keep this action's input so releasing cannot erase its own transition.
            previous_holder = getattr(getattr(self.loop, 'current', None), 'holder', None)
            primitives = getattr(self.perception, 'primitives', None)
            track_observation = (name == 'move_to' and getattr(primitives, 'temporal_tracking', False)
                                 and getattr(primitives, 'active_instance_id', None) is not None)
            with authority:
                if continued or inline or closure or track_observation:
                    result, trace = self.perception.capture_move(arm, original, bound.args, bound.kwargs, gripper=grip)
                else:
                    result, trace = original(*bound.args, **bound.kwargs), ()
            if name == "move_to":
                self.last_destination[arm] = params["xyz"]
            records = self.robo._ledger.records[index:]
            for record in records:
                event = self.dependencies.observe(record, close=self.robo.CLOSE, open_=self.robo.OPEN,
                                                  cell=self.kit._cell_index)
                if event and event["review_required"]:
                    self.pending[arm] = event
                elif event:
                    self.pending.pop(arm, None)
            observed = (self.perception.after(name, arm, grip, result, context, trace=trace)
                        if trace else self.perception.after(name, arm, grip, result, context))
            if self.loop is not None:
                self.loop.after(name, params, result, observed, previous_holder=previous_holder)
            if self.scene is not None and result.steps_used > 0:
                if name == 'set_gripper' and grip == self.robo.CLOSE:
                    getattr(self.scene, 'contact_regions', {}).pop(arm, None)
                if grip == self.robo.CLOSE or carried is not None:
                    self.scene.released.pop(arm, None)
                if (release_hand is not None and not result.truncated
                        and (result.opening if name == "set_gripper" else self.robo.state().arm(arm).gripper) >= .90):
                    self.scene.record_release(arm, carried, release_hand)
            if observed and records:
                active = observed.get("active_view") or {}
                reason = ("observation_pose_not_restored" if active.get("restored") is False else
                          "selected_target_stationary" if observed["status"] == "stationary" else None)
                if reason:
                    event = {"reason": reason, "arm": arm, "source": {"call": records[-1].index}}
                    self.pending[arm] = event
                    if reason == "observation_pose_not_restored":
                        self.pending["left" if arm == "right" else "right"] = event
            return result

        setattr(self.robo, name, checked)

    def instance_handoff(self):
        """Expose confirmed identity and separately labelled motion predictions.

        No new observation or approval is performed. In particular, a held
        world's Z coordinate is not inferred again from table-supported masks.
        """
        memory = getattr(self.perception.primitives, 'instance_geometry', None)
        if memory is None:
            return []
        held=[]
        for arm, start in self.perception.carried.items():
            identity=start.target.instance_id
            record=memory.records.get(identity,{})
            prediction=record.get('prediction')
            if record.get('holder') != arm or prediction is None:
                continue
            held.append({'instance_id':identity,'query':start.target.query,'holder':arm,
                         'identity_basis':'visually_confirmed_lift',
                         'center_xyz_m':prediction['center_xyz'].tolist(),
                         'pose_source':prediction['kind'],'source_frame':prediction.get('source_frame'),
                         'shape_prior':record.get('shape'),
                         'limitation':'Pose follows measured gripper motion; it is not a fresh visual pose or proof against slip.'})
        return held

    def execute(self, execute, code, step, **options):
        self.pending = {}
        self.paused_at = None
        self.latest = None
        self.adaptation = []
        self.running = True
        try:
            result = execute(code, **options)
        finally:
            self.running = False
        perceived = self.perception.take_reports()
        review_images = getattr(self.perception, 'take_review_images', lambda: [])()
        if review_images:
            step = self.perception.primitives.env.get_status()['step']
            for _, _, source in review_images:
                source['current_at_delivery'] = source['phase'] == 'after_lift' and source['native_step'] == step
            result.images[:0] = [data for _, data, _ in review_images]
            result.result['images'] = [label for label, _, _ in review_images] + result.result.get('images', [])
            result.result['image_provenance'] = {label: source for label, _, source in review_images}
            if 'visual_images' in result.result:
                result.result['visual_images'][:0] = [None] * len(review_images)
        if self.loop is not None:
            # Deliver the bound target/relationship after the initial observation
            # cell, before the executor commits to a different grasp or invents
            # a destination. Physical-first cells still prepare in before().
            if self.loop.current is None and self.loop.last_prepare_step is None:
                try:
                    self.loop.prepare()
                except (ValueError, RuntimeError, OSError):
                    pass  # prepare() records the unresolved evidence explicitly.
            reports = self.loop.take_reports()
            if reports:
                result.result['interaction_loop'] = reports
                self.latest = {'interaction_loop': reports}
            exception = result.result.get('exception') or ''
            last_line = exception.strip().split('\n')[-1]
            if last_line.partition(':')[0].rsplit('.', 1)[-1] == 'InteractionPending':
                result.result.pop('exception', None)
                result.result['interaction_pending'] = {
                    'reason': last_line.partition(':')[2].strip(),
                    'remaining_code_executed': False,
                    'next': 'Review the bound target and observation feedback before the next physical action; this is not a Python/schema error.'}
        # Deliver positive same-instance motion evidence to PoS. Unresolved
        # shadow estimates remain diagnostic, not another approval requirement.
        delivered = ([r for r in perceived if r.get('status') == 'confirmed']
                     if self.operation_assistance else perceived)
        if delivered:
            result.result["interaction_perception"] = delivered
        if self.adaptation:
            for item in self.adaptation:
                item.setdefault("goal", step.get("goal"))
            result.result["scene_adaptation"] = self.adaptation
            self.latest = {"goal": step.get("goal"), "scene_adaptation": self.adaptation}
            exception = result.result.get("exception") or ""
            last_line = exception.strip().split("\n")[-1].partition(":")[0]
            if last_line.rsplit(".", 1)[-1] == "InteractionReviewRequired":
                result.result.pop("exception", None)
        if self.operation_assistance or not self.pending or result.result.get("episode_finished"):
            return result
        if (result.result.get("exception") or result.result.get("error")) and self.paused_at is None:
            return result
        event = max(self.pending.values(), key=lambda item: item["source"]["call"])
        arm = event["arm"]
        reason = event["reason"]
        self.latest = {"goal": step.get("goal"), "phase": step.get("phase"),
                       "arm": arm, "reason": reason, "source_call": event["source"]["call"]}
        if self.adaptation:
            self.latest["scene_adaptation"] = self.adaptation
        if self.paused_at is not None:
            result.result.pop("exception", None)
            self.latest["paused_before_dependent_action"] = True
        if reason == "ik_refused_no_execution":
            self.latest["next"] = "preview_alternative"
        elif reason == "observation_pose_not_restored":
            self.latest["next"] = "inspect_arm_pose"
        else:
            self.latest["next"] = "reobserve"
            try:
                self.observe(arm, reason, step, result)
            except (OSError, RuntimeError, ValueError) as exc:
                self.latest["observation_error"] = type(exc).__name__
        result.result["interaction_recovery"] = self.latest
        self.phases.event("interaction_recovery", **self.latest)
        return result

    def consume_loop_view(self):
        loop = getattr(self, 'loop', None)
        return loop is None or loop.current is None or loop.current.consume('view')

    @record_observation('lift_identity_view')
    def resolve_lift_view(self, arm, target, carried, holding, *, source_chroma=None,
                          motion_anchor=None):
        """Move the empty arm only when a new view can discriminate both poses."""
        started = monotonic()
        primitives = self.robo._backend.toolkit._primitives
        state = self.robo.state()
        idle = "left" if arm == "right" else "right"
        hand, observer = state.arm(arm), state.arm(idle)
        status = primitives.env.get_status()
        step = status["step"]
        camera = f"cam_{idle}_wrist"
        report = {"accepted": False, "camera": camera, "start_step": step,
                  "native_steps": 0, "reason": "not_attempted"}
        spare = status.get("step_limit", 0) - step
        if state.truncated or observer.gripper < .90 or spare < 60 or self.active_lift_views >= 2:
            report["reason"] = "unavailable_arm_or_budget"
            return report

        rest = target.surface
        seed = (np.median(rest, axis=0) + np.median(carried, axis=0)) / 2
        holder_state = {f"{arm}_arm_joint_state": hand.joints, f"{arm}_ee_joint_state": hand.gripper}

        def score_view(view):
            robot = sight.robot_pixels(view, holder_state, scale=1., between=False)
            first = sam3_grasp.expected_region(view, rest, robot)
            second = sam3_grasp.expected_region(view, carried, robot)
            if first is None:
                return None
            if second is None:
                hidden = sam3_grasp.projected_mask(view, carried)
                return .45 * first.sum() ** .5 if hidden is not None and sam3_grasp.iou(first, hidden) < .35 else None
            separation = 1. - sam3_grasp.iou(first, second)
            return separation * min(first.sum(), second.sum()) ** .5 if separation > .45 else None

        pose = select_wrist_pose(idle, observer, arm, hand, seed, score_view=score_view,
                                 step_budget=min(52 if self.scene is not None else 44, spare - 25),
                                 near_views=self.scene is not None)
        if pose is None:
            if self.scene is not None and holding:
                return self.recheck_held_wrist(arm, target, carried, state, step, started, source_chroma,
                                               motion_anchor)
            return {**report, "reason": "no_discriminating_round_trip", "elapsed_s": monotonic() - started}

        if not self.consume_loop_view():
            return {**report, "reason": "shared_view_budget_exhausted"}
        self.active_lift_views += 1
        report.update(reason="view_motion_incomplete", commanded_xyz_m=pose[0])
        try:
            moved = self.exact_move(idle, *pose, 0.)
            if moved.reached and not moved.blocked and not moved.truncated:
                obs = tools._obs(primitives)
                report["capture_step"] = primitives.env.get_status()["step"]
                options = {"source_chroma": source_chroma} if source_chroma is not None else {}
                report["reading"] = sam3_grasp.compare_lift_view(
                    primitives, target, obs, camera, rest, carried, holding,
                    min_overlap=.55, allow_occluded_carry=True, **options)
                report["reason"] = "reading"
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            report["reason"] = type(exc).__name__
        finally:
            try:
                current = self.robo.state()
                if not current.truncated and primitives.env.get_status()["step"] > step:
                    restored = self.exact_move(idle, observer.tcp_pos, observer.pitch,
                                               observer.yaw, observer.roll)
                    report["restored"] = bool(restored.reached and not restored.blocked)
                elif not current.truncated:
                    report["restored"] = True
            except (OSError, RuntimeError, ValueError):
                report["restored"] = False
        after = self.robo.state().arm(arm)
        stable = (np.linalg.norm(np.subtract(hand.tcp_pos, after.tcp_pos)) <= .004
                  and kin.rotation_error(kin.rot_from_quat(hand.eef_quat),
                                         kin.rot_from_quat(after.eef_quat)) <= 3.
                  and abs(hand.gripper - after.gripper) <= .08)
        final_step = primitives.env.get_status()["step"]
        reading = report.get("reading", {})
        report.update(accepted=bool(report.get("restored") and stable
                                    and reading.get("status") in ("confirmed", "stationary")),
                      holder_stable=bool(stable), end_step=final_step, native_steps=final_step - step,
                      elapsed_s=monotonic() - started)
        return report

    @record_observation('held_wrist_identity_view')
    def recheck_held_wrist(self, arm, target, carried, state, step, started, source_chroma,
                          motion_anchor):
        """Use a short horizontal wrist move when the empty arm cannot see the lift."""
        hand = state.arm(arm)
        camera = f"cam_{arm}_wrist"
        primitives = self.perception.primitives
        report = {"accepted": False, "camera": camera, "start_step": step,
                  "native_steps": 0, "reason": "no_discriminating_round_trip"}
        if hand.tcp_pos[2] - target.top_z < .025:
            return report
        rotation = kin.rot_from_quat(hand.eef_quat)
        initial = np.asarray(hand.tcp_pos)
        options = []
        for offset in ([.035, 0., 0.], [-.035, 0., 0.], [0., .035, 0.], [0., -.035, 0.]):
            xyz = initial + offset
            flange = xyz - kin.TCP_OFFSET * rotation[:, 0]
            view = sight.wrist_view([*flange, *hand.eef_quat])
            first = sam3_grasp.projected_mask(view, target.surface)
            second = sam3_grasp.projected_mask(view, carried + offset)
            if first is None or second is None or sam3_grasp.iou(first, second) > .45:
                continue
            end, home = np.eye(4), np.eye(4)
            end[:3, :3] = home[:3, :3] = rotation
            end[:3, 3], home[:3, 3] = xyz, initial
            plan = self.scene.plan(arm, hand.joints, (end, home), state)
            if plan is not None and plan[1] <= 28:
                options.append((int(first.sum()), xyz))
        if not options:
            return report
        attempts = []
        for _, xyz in sorted(options, key=lambda item: item[0], reverse=True):
            if self.active_lift_views >= 2 or self.scene.spare() < 30:
                break
            if not self.consume_loop_view():
                break
            attempt = self.sample_held_wrist(arm, target, carried, hand, xyz, source_chroma, motion_anchor)
            attempts.append(attempt)
            report.update(attempt)
            if attempt["accepted"] or not attempt["restored"] or not attempt["holder_stable"]:
                break
        end = primitives.env.get_status()["step"]
        report.update(attempts=attempts, end_step=end, native_steps=end - step, elapsed_s=monotonic() - started)
        return report

    def sample_held_wrist(self, arm, target, carried, hand, xyz, source_chroma, motion_anchor):
        primitives = self.perception.primitives
        camera = f"cam_{arm}_wrist"
        initial = np.asarray(hand.tcp_pos)
        rotation = kin.rot_from_quat(hand.eef_quat)
        angles = (hand.pitch, hand.yaw, hand.roll)
        before = tools._obs(primitives) if motion_anchor is not None else None
        self.active_lift_views += 1
        report = {"reason": "view_motion_incomplete", "commanded_xyz_m": xyz.tolist()}
        try:
            if self.scene.run_move(arm, xyz, angles):
                observed = self.robo.state().arm(arm)
                delta = np.subtract(observed.tcp_pos, initial)
                if np.linalg.norm(delta) >= .02 and abs(observed.gripper - hand.gripper) <= .06:
                    transform = kin.rot_from_quat(observed.eef_quat) @ rotation.T
                    moved = sam3_grasp.carried_surface(carried, delta, transform, initial)
                    report["capture_step"] = primitives.env.get_status()["step"]
                    latest = tools._obs(primitives)
                    report["reading"] = sam3_grasp.compare_lift_view(
                        primitives, target, latest, camera, target.surface, moved,
                        True, min_overlap=.55, allow_occluded_carry=True, source_chroma=source_chroma)
                    reading = report["reading"]
                    if (before is not None and reading["status"] == "unknown" and reading["rest"] == "no_match"
                            and not reading["competing_instances"] and kin.rotation_error(rotation,
                                kin.rot_from_quat(observed.eef_quat)) < 2.):
                        reading["tracked_motion"] = verify_after_wrist_shift(before, latest, camera, motion_anchor)
                        if reading["tracked_motion"]["status"] == "confirmed":
                            reading["status"] = "confirmed"
                    report["reason"] = "reading"
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            report["reason"] = type(exc).__name__
        finally:
            try:
                report["restored"] = self.scene.run_move(arm, initial, angles)
            except (OSError, RuntimeError, ValueError):
                report["restored"] = False
        after = self.robo.state().arm(arm)
        stable = abs(after.gripper - hand.gripper) <= .06
        report.update(holder_stable=stable, accepted=bool(report["restored"] and stable and
                      report.get("reading", {}).get("status") in ("confirmed", "stationary")))
        return report

    def observe(self, arm, reason, step, result):
        state = self.robo.state()
        if state.truncated or arm not in kin.ARMS:
            return
        xyz = np.asarray(self.last_destination.get(arm), dtype=float)
        valid_xyz = xyz.shape == (3,) and np.isfinite(xyz).all()
        key = (step.get("goal"), arm, reason, *(np.rint(xyz / .06).astype(int) if valid_xyz else ()))
        idle = "left" if arm == "right" else "right"
        cameras = ["cam_head", f"cam_{arm}_wrist"]
        pose = None
        observer = state.arm(idle)
        primitives = self.robo._backend.toolkit._primitives
        status = primitives.env.get_status()
        spare = status.get("step_limit", 0) - status.get("step", 0)
        if (valid_xyz and .78 <= xyz[2] <= 1.18 and observer.gripper >= .90 and key not in self.inspected
                and len(self.inspected) < 4 and spare >= 70):
            self.inspected.add(key)
            pose = select_wrist_pose(idle, observer, arm, state.arm(arm), xyz)
        before = status["step"]
        capture = None
        if pose is not None and not self.consume_loop_view():
            pose = None
        if pose is not None:
            point, pitch, yaw = pose
            sent = False
            try:
                sent = True
                moved = self.exact_move(idle, point, pitch, yaw, 0.)
                if moved.reached and not moved.blocked:
                    capture = self.phases.observe_scene(cameras=["cam_head", f"cam_{idle}_wrist"])
            finally:
                if sent and not self.robo.state().truncated:
                    restored = self.exact_move(idle, observer.tcp_pos, observer.pitch,
                                               observer.yaw, observer.roll)
                    self.latest["wrist_restored"] = bool(restored.reached and not restored.blocked)
        if capture is None and not self.robo.state().truncated:
            capture = self.phases.observe_scene(cameras=cameras)
        self.latest["native_steps"] = primitives.env.get_status()["step"] - before
        displayed, self.kit._displayed = self.kit._displayed, []
        if not capture:
            return
        labels = result.result.setdefault("images", [])
        aliases = {}
        for index, image in enumerate(displayed):
            label = f"interaction_recovery_{len(labels)}"
            aliases[f"display_{index}"] = label
            labels.append(label)
            result.images.append(_to_png(image))
        self.latest["frames"] = {cam: aliases.get(data["display_label"]) for cam, data in capture["frames"].items()}
        self.latest["observed_step"] = capture["step"]

    def exact_move(self, arm, xyz, pitch, yaw, roll, *, gripper=0):
        params = dict(xyz=list(xyz), arm=arm, pitch=pitch, yaw=yaw, roll=roll,
                      path="line", gripper=gripper, allow_half_turn=False)
        return self.robo._stateful("move_pose", params, lambda payload: self.robo._move(arm, xyz, payload))
