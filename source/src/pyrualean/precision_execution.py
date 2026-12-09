"""Automatic RGB re-observation on the native close-approach motion path."""
from collections import Counter, deque
from dataclasses import replace
from functools import wraps
from itertools import combinations
from contextlib import contextmanager

import numpy as np
from .perception_quality import record_observation

from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools
from .openvl_geometry import calibrated_view
from .pixel_parts import PixelParts

CONTACT_BAND_M = .105
MIN_DESCENT_M = .012
MAX_LATERAL_APPROACH_M = .075
ASSOCIATION_M = .050
AGREEMENT_M = .012
MAX_SHIFT_M = .018
MIN_SHIFT_M = .003
TCP_TOLERANCE_M = .005


class PrecisionEvidenceConflict(ValueError):
    """An associated close-range observation conflicts with the proposed approach."""


def close_approach(start, goal):
    return (goal[2] <= kin.TABLE_Z + CONTACT_BAND_M
            and start[2] - goal[2] >= MIN_DESCENT_M
            and np.linalg.norm(start[:2] - goal[:2]) <= MAX_LATERAL_APPROACH_M)


def choose_reference(references, goal):
    """Choose a nearby previously selected instance; avoid competing centres."""
    ranked = sorted(
        (float(np.linalg.norm(np.subtract(item["xyz_m"][:2], goal[:2]))), index, item)
        for index, item in enumerate(references)
    )
    if not ranked or ranked[0][0] > ASSOCIATION_M:
        return None
    first = ranked[0][2]
    for distance, _, other in ranked[1:]:
        if distance - ranked[0][0] > .012:
            break
        if np.linalg.norm(np.subtract(first["xyz_m"][:2], other["xyz_m"][:2])) > .018:
            return None
    return first


def assess_refinement(reference, measurements):
    """Decide whether a bounded XY correction preserves the selected target."""
    accepted = [m for m in measurements if m["status"] == "measured"]
    if len(accepted) < 2:
        return "uncertain", None
    xy = np.array([m["xyz_m"][:2] for m in accepted])
    if any(np.linalg.norm(a - b) > AGREEMENT_M for a, b in combinations(xy, 2)):
        return "conflict" if reference else "uncertain", None
    if reference is None:
        return "region_agrees_identity_unknown", None
    shift = xy.mean(axis=0) - reference["xyz_m"][:2]
    distance = np.linalg.norm(shift)
    if distance > MAX_SHIFT_M:
        return "conflict", None
    return ("refined", shift) if distance >= MIN_SHIFT_M else ("agrees", None)


class PrecisionExecution:
    def __init__(self, kit, outcomes, *, active_view=False, contact_execution=False,
                 legacy_feedback=False, surface_contact_xy=False, press_cycle_gate=False,
                 pixel_height_recheck=False, allow_semantic_lift=True):
        self.robo = kit.robo
        self.phases = outcomes.phases
        self.primitives = self.robo._backend.toolkit._primitives
        self.references = deque(maxlen=8)
        self.lift_targets = {}
        self.evidence_adapter = getattr(kit, "evidence_adapter", None)
        self.reports = deque(maxlen=4)
        self.press_cycle_gate = press_cycle_gate
        self.pixel_height_recheck = pixel_height_recheck
        self.contact_execution = contact_execution
        self.pixel_parts = PixelParts()
        self.pixel_surfaces = None
        self.surfaces = None
        if surface_contact_xy:
            from .surface_observation import SurfaceObservations
            self.surfaces = SurfaceObservations()
            self.pixel_surfaces = SurfaceObservations()
        self.legacy_feedback = legacy_feedback
        self.allow_semantic_lift = allow_semantic_lift
        self.pending = {}
        self.press_counts = Counter()
        self.active_view = active_view
        self.view_attempts = set()
        self.destination_authorized = False
        self.install()

    @contextmanager
    def authorize_destination(self):
        """An outer coordinator owns geometry; retain contact tracking and receipts."""
        previous = self.destination_authorized
        self.destination_authorized = True
        try:
            yield
        finally:
            self.destination_authorized = previous

    def install(self):
        project = getattr(self.robo, "back_project", None)
        if project is not None:
            @wraps(project)
            def back_project(*args, **kwargs):
                observer = self.pixel_surfaces
                previous = getattr(self.primitives, "pixel_mask_observer", None)
                if observer:
                    observer.selected = None
                    self.primitives.pixel_mask_observer = observer.capture
                try:
                    point = project(*args, **kwargs)
                finally:
                    if observer:
                        self.primitives.pixel_mask_observer = previous
                ref = self.pixel_parts.record(point, self.robo.state().step)
                if ref is not None:
                    if observer:
                        observer.bind(ref, [r for _, r in self.pixel_parts.entries])
                    self.phases.event("pixel_part_selected", **ref)
                return point

            self.robo.back_project = back_project
        for name in ("locate", "locate_candidate"):
            original = getattr(self.robo, name, None)
            if original is not None:
                setattr(self.robo, name, self.wrap_locate(name, original))
        original = self.robo.move_to
        self.native_move = original

        @wraps(original)
        def move(xyz, arm="right", gripper=0, pitch=None, yaw=None, roll=None, path="auto", operation=None, part=None):
            # Preserve the primitive's established argument errors.
            params = dict(arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path)
            goal = np.asarray(xyz, dtype=float)
            if goal.shape != (3,) or not np.isfinite(goal).all() or arm not in kin.ARMS:
                return original(xyz, **params)
            executor = original
            rgb3d = getattr(self,"rgb3d",None)
            if operation != "transit" and rgb3d and rgb3d.closed_loop:
                executor = lambda target, **motion: rgb3d.approach(original,target,motion)
            state = self.robo.state()
            if operation not in (None, "grasp", "press", "transit"):
                raise ValueError("unknown contact operation")
            start = np.asarray(state.arm(arm).tcp_pos)
            downward = goal[2] <= kin.TABLE_Z + CONTACT_BAND_M and goal[2] < start[2] - .003
            pressing = operation == "press" or ((self.press_cycle_gate or self.pixel_height_recheck) and operation is None and
                        (gripper > 0 or (gripper == 0 and state.arm(arm).gripper < .05)))
            previous = self.pending.get(arm, {})
            if self.press_cycle_gate and pressing and downward and previous.get("kind") == "press":
                # An uninterrupted second push cannot start another cycle.
                retreat = start.copy()
                retreat[2] += .045
                release = move(retreat, **{**params, "path": "line", "gripper": 0}, operation="transit")
                if (release.contact_result or {}).get("status") != "confirmed":
                    raise PrecisionEvidenceConflict("Retracted; rebound unconfirmed. Inspect before another press.")
                state = self.robo.state()
                start = np.asarray(state.arm(arm).tcp_pos)
            verified_surface = None
            if self.pixel_height_recheck and downward and pressing and not state.truncated:
                pixel, _ = self.pixel_parts.resolve(goal, part)
                if pixel and (pixel.get("views") or 0) < 2:
                    correction = self.verify_pixel_height(pixel, arm)
                    verified_surface = np.asarray(pixel["xyz_m"]) + correction
                    goal = goal + correction
                    xyz = goal.tolist()
                    if part is None:
                        part = next(point for point, ref in self.pixel_parts.entries if ref is pixel)
            if self.contact_execution and arm in self.pending and goal[2] > start[2] + .008:
                pending = self.pending.pop(arm)
                track = pending["track"]
                clip = pending.get("multiview") if pending["kind"] == "grasp" else None
                result = self.motion_with_frames(original, xyz, params, track,
                                                 lift_start=start if pending["kind"]=="grasp" else None, clip=clip)
                if self.legacy_feedback:
                    from . import contact_motion as contact
                    after = self.observe_contact(contact.displacement, track)
                    status = contact.event_status(pending["kind"], pending["point"], pending.get("down"),
                                                  after, np.asarray(result.final_xyz)-start)
                else:
                    status = track.status(pending["kind"], np.asarray(result.final_xyz)-start) if track else "unknown"
                if self.press_cycle_gate and pending["kind"] == "press":
                    peak = pending.get("down_peak", 0.)
                    from .contact_motion import press_cycle_status
                    status = press_cycle_status(track, peak)
                    if status != "confirmed" and not self.robo.state().truncated:
                        retry = np.array(result.final_xyz)
                        retry[2] += .035
                        second = self.motion_with_frames(original, retry.tolist(),
                                                         {**params, "path": "line", "gripper": 0}, track)
                        result = replace(second, steps_used=result.steps_used + second.steps_used)
                        status = press_cycle_status(track, peak)
                receipt = {"operation": pending["kind"], "status": status, "arm": arm,
                           "pixel_part": pending.get("pixel_part"),
                           "visual_evidence": dict(track.last) if track and not self.legacy_feedback else {"reason":"no_target_mask"},
                           "source_step": pending["step"], "after_step": self.robo.state().step}
                lift_target = pending.get("lift_target")
                if (lift_target is not None and pending["kind"] == "grasp"
                        and pending.get("close_holding") is not None):
                    from .sam3_grasp import verify_bound_short_lift

                    end = self.robo.state().arm(arm)
                    evidence = verify_bound_short_lift(
                        self.primitives, lift_target, arm, state.arm(arm), end,
                        pending.get("close_holding"),
                    )
                    receipt["visual_evidence"]["bound_short_lift"] = evidence
                    receipt["status"] = evidence["status"]
                elif clip is not None and status == "unknown":
                    from .multiview_lift import verify_identity
                    evidence = verify_identity(clip.verify(np.asarray(result.final_xyz)-start),self.primitives,
                                               pending["point"],pending.get("identity_query"))
                    if evidence:
                        receipt["visual_evidence"]["multiview_lift"] = evidence
                        receipt["status"] = evidence["status"]
                    if (self.allow_semantic_lift and receipt["status"] == "unknown"
                            and pending.get("identity_query")):
                        from .semantic_lift import check
                        semantic = check(clip, pending["identity_query"], np.asarray(result.final_xyz)-start)
                        if semantic:
                            receipt["visual_evidence"]["semantic_lift"] = semantic
                            if semantic["status"] == "confirmed":
                                receipt["status"] = "confirmed"
                if pending["kind"] == "press":
                    xy = pending["point"][:2]
                    key = min(self.press_counts, key=lambda p: np.linalg.norm(xy-p), default=None)
                    if key is None or np.linalg.norm(xy-key) > AGREEMENT_M:
                        key = tuple(map(float, xy))
                    self.press_counts[key] += int(status == "confirmed")
                    receipt.update(target=pending["target"], center_xy_m=list(key),
                                   confirmed_cycles=self.press_counts[key])
                self.reports.append(receipt)
                self.phases.event("contact_outcome", **receipt)
                return replace(result, contact_result=receipt)
            if (self.contact_execution and not self.legacy_feedback and not state.truncated and operation is None
                    and not close_approach(start, goal) and goal[2] <= kin.TABLE_Z + CONTACT_BAND_M
                    and start[2]-goal[2] >= MIN_DESCENT_M):
                # Observe diagonal descents without routing their motion through refinement.
                from . import contact_motion as contact
                self.pending.pop(arm, None)
                pixel, link = self.pixel_parts.resolve(goal, part)
                track = self.observe_contact(contact.start_surface, goal, "press")
                result = self.motion_with_frames(executor, xyz, params, track)
                if result.steps_used and not result.ik_error:
                    self.pending[arm] = dict(kind="press", point=goal.copy(), track=track,
                                             target=None, step=state.step, pixel_part=pixel,
                                             down_peak=getattr(track, "peak", 0.))
                    if pixel:
                        self.phases.event("pixel_part_motion", pixel_part=pixel, pixel_association=link,
                                          source_step=state.step, arm=arm, commanded_xyz_m=goal.tolist(),
                                          final_xyz_m=list(result.final_xyz))
                return result
            if operation == "transit" or state.truncated or (not operation and not close_approach(start, goal)):
                return original(xyz, **params)
            return self.run(executor, state.step, goal, params, operation=operation, part=part,
                            verified_surface=verified_surface)

        self.robo.move_to = move
        if self.contact_execution:
            original_grip = self.robo.set_gripper

            @wraps(original_grip)
            def grip(arm, gripper, opening=None):
                result = original_grip(arm, gripper, opening)
                if gripper < 0:
                    self.pending.pop(arm, None)
                elif arm in self.pending:
                    self.pending[arm]["kind"] = "grasp"
                    if getattr(result, "steps_used", 0):
                        self.pending[arm]["close_holding"] = result.holding
                return result

            self.robo.set_gripper = grip
            original_home = self.robo.home

            @wraps(original_home)
            def home(arm="both"):
                for side in kin.ARMS if arm == "both" else (arm,):
                    self.pending.pop(side, None)
                return original_home(arm)

            self.robo.home = home

    def motion_with_frames(self, original, xyz, params, track, lift_start=None, clip=None):
        if (track is None and clip is None) or self.legacy_feedback:
            return original(xyz, **params)
        import cv2
        def sample(obs):
            if previous is not None:
                previous(obs)
            if clip is not None:
                clip.append(obs)
            if track is None:
                return
            try:
                travel = None
                if lift_start is not None:
                    arm = params["arm"]
                    joints = tools._joints(tools._shown(obs), arm)
                    travel = kin.tcp(kin.fk(arm,joints))-lift_start
                track.update(obs["vision"]["cam_head"]["color"],travel)
            except (cv2.error, ValueError):
                track.valid = False
                track.last = {"reason": "invalid_frame"}
        previous = getattr(self.primitives, "contact_frame", None)
        self.primitives.contact_frame = sample
        try:
            return original(xyz, **params)
        finally:
            self.primitives.contact_frame = previous

    def observe_contact(self, fn, *args):
        import cv2
        try:
            return fn(self.primitives, *args)
        except (cv2.error, OSError, RuntimeError, ValueError):
            return None

    def wrap_locate(self, name, original):
        @wraps(original)
        def locate(*args, **kwargs):
            surfaces = getattr(self, "surfaces", None)
            retain_identity = (
                getattr(self, "contact_execution", False) and not self.legacy_feedback
                and hasattr(self, "primitives")
            )
            captured = None
            if surfaces or retain_identity:
                previous = getattr(self.primitives, "selected_mask_observer", None)
                if surfaces:
                    surfaces.selected = None

                def capture(obs, camera, mask):
                    nonlocal captured
                    if previous is not None:
                        previous(obs, camera, mask)
                    if surfaces:
                        surfaces.capture(obs, camera, mask)
                    if retain_identity:
                        # Mask freshness follows simulator frames, not policy actions.
                        native_step = self.primitives.env.get_status()["step"]
                        captured = (obs, camera, mask.copy(), native_step)

                self.primitives.selected_mask_observer = capture
            try:
                result = original(*args, **kwargs)
                if (name == "locate" and self.contact_execution and not self.legacy_feedback
                        and (not result.found or (result.center_xyz is None
                             and getattr(result, "multiview_geometry", None) is None))
                        and len(args) <= 1 and "camera" not in kwargs):
                    for camera in ("cam_left_wrist", "cam_right_wrist"):
                        alternate = original(*args, camera=camera, **kwargs)
                        if alternate.found and alternate.center_xyz is not None:
                            result = alternate
                            break
            finally:
                if surfaces or retain_identity:
                    self.primitives.selected_mask_observer = previous
            if result.found and result.center_xyz is not None and result.top_z is not None:
                query_key = "text_prompt" if name == "locate" else "binding_id"
                key = str(args[0] if args else kwargs.get(query_key))
                point = list(result.center_xyz)
                query = key if name == "locate" else None
                adapter = getattr(self, "evidence_adapter", None)
                if name == "locate_candidate" and adapter is not None:
                    data = adapter.groundings.get(key, {}).get("data", {})
                    query = data.get("query")
                step = self.robo.state().step
                reference = {"target": key, "identity_query": query, "xyz_m": point,
                             "top_z_m": result.top_z, "views": result.views, "step": step}
                self.references.appendleft(reference)
                if captured is not None and isinstance(query, str) and query.strip():
                    from .sam3_grasp import bind

                    obs, camera, mask, native_step = captured
                    try:
                        self.lift_targets[id(reference)] = bind(
                            self.primitives, obs, camera, mask, query, point, result.top_z,
                            native_step,
                        )
                    except ValueError:
                        pass
                if retain_identity:
                    self.lift_targets = {id(ref): self.lift_targets[id(ref)] for ref in self.references
                                         if id(ref) in self.lift_targets}
                if surfaces:
                    surfaces.bind(self.references[0], self.references)
                self.phases.event("precision_target", target=key, source=name, step=self.robo.state().step,
                                  xyz_m=point, views=result.views, note=result.note)
            return result
        return locate

    def measure(self, obs, camera, seed):
        view = calibrated_view(self.phases.camera_meta(camera))
        r, c, depth = view.project(seed)
        row, col = round(float(r)), round(float(c))
        rejected = {"camera": camera, "status": "unavailable", "seed_rc": [row, col]}
        if (depth <= 0 or not (3 <= row < view.shape[0] - 3 and 3 <= col < view.shape[1] - 3)):
            return {**rejected, "reason": "outside_view"}
        image = obs["vision"][camera]["color"]
        shown = tools._shown(obs)
        robot = sight.robot_pixels(view, shown, own=tools._WRISTS.get(camera), scale=1., between=False)
        seed_on_robot = bool(robot[row, col])
        sam = self.primitives.sam3_client
        segment = sam.segment(image, point=[row, col], min_score=.2)
        if not segment.found:
            return {**rejected, "reason": "seed_on_robot" if seed_on_robot else "no_segment"}
        mask = np.asarray(segment.mask, dtype=bool)
        if mask.shape != view.shape or not mask[row, col] or mask.mean() > .10:
            return {**rejected, "reason": "seed_on_robot" if seed_on_robot else "not_a_local_region"}
        result = tools._locate_mask_result(
            self.primitives, obs, camera, mask, text_prompt=None, score=float(segment.score or 0),
            min_score=.2, rgb3d_localization=False,
        )
        point = result.get("center_xyz")
        if (point is None or result.get("views", 0) < 2 or result.get("height_guess")
                or result.get("robot_px_fraction", 0) > .35):
            return {**rejected, "reason": ("seed_on_robot" if seed_on_robot else
                                          result.get("geometry_error") or "weak_multiview_geometry"),
                    "views": result.get("views"), "height_guess": result.get("height_guess"),
                    "mask_pixels": int(mask.sum())}
        return {"camera": camera, "status": "measured", "xyz_m": list(point), "views": result["views"],
                "seed_rc": [row, col], "mask_pixels": int(mask.sum())}

    def read_views(self, cameras, seed):
        stamp = self.phases.stamp()
        obs = tools._obs(self.primitives)
        rows = []
        for camera in cameras:
            try:
                rows.append(self.measure(obs, camera, seed))
            except (OSError, RuntimeError, ValueError) as exc:
                rows.append({"camera": camera, "status": "unavailable", "reason": type(exc).__name__})
        if self.phases.stamp() != stamp:
            raise PrecisionEvidenceConflict("Scene changed while verifying the close approach. Reobserve before moving.")
        return rows

    def collect(self, goal, holder, reference):
        """Measure from the ordinary cameras, then seek one alternate look if needed."""
        seed = np.array([*goal[:2], max(kin.TABLE_Z + .015, goal[2])])
        if reference is not None:
            seed = np.array([*reference["xyz_m"][:2], reference["top_z_m"]])
        standard = ("cam_head", f"cam_{holder}_wrist")
        measurements = self.read_views(standard, seed)
        status, shift = assess_refinement(reference, measurements)
        if not self.active_view or status != "uncertain":
            return measurements, status, shift, []
        idle = "left" if holder == "right" else "right"
        camera = f"cam_{idle}_wrist"
        extra = self.read_views((camera,), seed)
        followup = [{"kind": "alternate_camera", "measurements": extra}]
        measurements = [*measurements, *extra]
        status, shift = assess_refinement(reference, measurements)
        if status != "uncertain":
            return measurements, status, shift, followup

        # At most one physical view attempt per arm and 5 cm target neighbourhood.
        key = (idle, *np.rint(seed[:2] / .05).astype(int).tolist())
        if key in self.view_attempts:
            return measurements, status, shift, followup
        self.view_attempts.add(key)
        moved = self.reposition(idle, holder, seed, standard)
        followup.append(moved)
        if moved["status"] in ("view_arm_unavailable", "no_clear_view_pose"):
            approach_arm = self.robo.state().arm(holder)
            if approach_arm.gripper >= .90 and approach_arm.tcp_pos[2] >= max(
                kin.TABLE_Z + .09, seed[2] + .065
            ):
                moved = self.reposition(holder, idle, seed, standard)
                followup.append(moved)
        if moved["status"] == "restored":
            status, shift = assess_refinement(reference, moved["measurements"])
        return measurements, status, shift, followup

    def verify_pixel_height(self, pixel, arm):
        seed = np.asarray(pixel["xyz_m"])
        camera = pixel["camera"]
        idle = "left" if arm == "right" else "right"

        def observe():
            view = calibrated_view(self.phases.camera_meta(camera))
            row, col, depth = view.project(seed)
            if depth <= 0:
                return {}
            # Preserve the selected ray in a fixed camera. A wrist ray must
            # account for any intervening approach by its carrier.
            rc = pixel["pixel_rc"] if camera == "cam_head" else (round(float(row)), round(float(col)))
            return tools.probe(self.primitives, *rc, camera=camera)

        def supported(answer):
            return (answer.get("surface") == "object" and (answer.get("views") or 0) >= 2
                    and not answer.get("height_guess") and
                    np.linalg.norm(np.subtract(answer["world_xyz"], seed)[:2]) <= MAX_SHIFT_M)

        answer = observe()
        motion = None
        if not supported(answer):
            motion = self.reposition(idle, arm, seed, (), observe=observe)
            if motion["status"] in ("no_clear_view_pose", "view_arm_unavailable"):
                carrier = self.robo.state().arm(arm)
                if carrier.gripper >= .90 and carrier.tcp_pos[2] >= seed[2] + .065:
                    motion = self.reposition(arm, idle, seed, (), observe=observe)
            answer = motion.get("observation", {}) if motion["status"] == "restored" else {}
        accepted = supported(answer)
        self.phases.event("pixel_height_recheck", pixel_part=pixel, accepted=bool(accepted),
                          observation=answer, view_motion=motion, arm=arm)
        if not accepted:
            raise PrecisionEvidenceConflict("Selected surface height lacks a corroborating view. Reobserve before contact.")
        return np.subtract(answer["world_xyz"], seed)

    @record_observation('precision_wrist_view')
    def reposition(self, idle, holder, seed, standard, observe=None):
        state = self.robo.state()
        initial, stationary = state.arm(idle), state.arm(holder)
        result = {"kind": "active_wrist", "camera": f"cam_{idle}_wrist"}
        if state.truncated or initial.gripper < .90:
            return {**result, "status": "view_arm_unavailable"}
        pose = select_wrist_pose(idle, initial, holder, stationary, seed)
        if pose is None:
            return {**result, "status": "no_clear_view_pose"}
        xyz, pitch, yaw = pose
        result["xyz_m"] = xyz
        first_record = len(self.robo._ledger)
        outgoing = self.native_move(xyz, arm=idle, pitch=pitch, yaw=yaw, roll=0., path="line")
        try:
            if outgoing.reached and not outgoing.blocked:
                cameras = tuple(dict.fromkeys((*standard, result["camera"])))
                if observe is None:
                    result["measurements"] = self.read_views(cameras, seed)
                else:
                    result["observation"] = observe()
        finally:
            restored = self.native_move(initial.tcp_pos, arm=idle, pitch=initial.pitch, yaw=initial.yaw,
                                        roll=initial.roll, path="line")
        result["motion_ledger_indices"] = [
            row.index for row in self.robo._ledger.records[first_record:] if row.tool == "move_pose"
        ]
        result["native_view_steps"] = outgoing.steps_used + restored.steps_used
        current = self.robo.state().arm(holder)
        if (not restored.reached or restored.blocked
                or np.linalg.norm(np.subtract(current.tcp_pos, stationary.tcp_pos)) > .002):
            return {**result, "status": "restore_failed"}
        return {**result, "status": "restored" if "measurements" in result or "observation" in result else "view_motion_incomplete"}

    def run(self, original, step, goal, params, *, operation=None, part=None, verified_surface=None):
        parts = getattr(self, "pixel_parts", None)
        pixel, association = parts.resolve(goal, part) if parts else (None, "unlinked")
        reference = choose_reference(self.references, goal)
        authorized = getattr(self, 'destination_authorized', False)
        measurements, status, shift, followup = (([], 'coordinator_geometry', None, []) if authorized
                                                else self.collect(goal, params["arm"], reference))
        destination = goal.copy()
        if shift is not None:
            destination[:2] += shift
        kind = None
        track = None
        surface_observation = None
        if self.contact_execution:
            from . import contact_motion as contact
            self.pending.pop(params["arm"], None)
            state = self.robo.state().arm(params["arm"])
            fresh = reference and step - reference["step"] <= 12 and not authorized
            samples = [m["xyz_m"] for m in measurements if m["status"] == "measured"]
            point = None
            if fresh and reference["views"] >= 2:
                point = np.asarray(reference["xyz_m"], float)
            agreed = status in ("agrees", "refined", "region_agrees_identity_unknown")
            if agreed and len(samples) >= 2 and np.ptp(np.asarray(samples)[:, 2]) <= .012:
                measured = np.median(samples, axis=0)
                if np.linalg.norm(measured[:2]-goal[:2]) <= MAX_SHIFT_M and (fresh or operation):
                    point = measured
            surface_z = (reference["top_z_m"] if fresh else
                         2*point[2]-kin.TABLE_Z if point is not None else None)
            if point is not None and (operation or goal[2] <= surface_z + .020):
                kind = operation
                if kind is None:
                    if params["gripper"] < 0 or (params["gripper"] == 0 and state.gripper > .9):
                        kind = "grasp"
                    elif params["gripper"] >= 0 and state.gripper < .01:
                        kind = "press"
                if kind:
                    destination[:2] = point[:2]
                    if kind == "grasp":
                        destination[2] = max(kin.TABLE_Z + .015, point[2])
                    params = contact.feasible_params(state, destination, params)
                    surface = np.array([*point[:2], surface_z])
            # Image-space outcome evidence can still be available when metric depth is uncertain.
            estimated = (surface if kind == "press" else destination).tolist() if kind else None
            if kind is None and (operation or state.gripper < .05 or state.gripper > .90):
                # Descent followed by withdrawal is a surface-contact probe. A close
                # between those motions changes the pending check to object following.
                kind = operation or "press"
                surface = np.array([*goal[:2], reference["top_z_m"]]) if reference else goal.copy()
            if kind:
                observer, observed_ref = getattr(self, "surfaces", None), reference
                if pixel is not None:
                    observer, observed_ref = getattr(self, "pixel_surfaces", None), pixel
                if (not authorized and observer and kind == "press" and observed_ref and step - observed_ref["step"] <= 12
                        and (operation == "press" or state.gripper < .05) and status != "conflict"):
                    surface_observation = observer.get(observed_ref)
                    if surface_observation.get("xyz") is not None:
                        xy = np.asarray(surface_observation["xyz"][:2])
                        if pixel is not None and association == "explicit":
                            xy = xy + (goal[:2] - pixel["xyz_m"][:2])
                        applied = np.linalg.norm(xy - destination[:2]) <= MAX_SHIFT_M
                        surface_observation = dict(surface_observation, applied=bool(applied))
                        if applied:
                            destination[:2] = xy
                            surface[:2] = xy
                            if observed_ref is pixel:
                                surface[2] = pixel["top_z_m"]
                            estimated = surface.tolist()
                if verified_surface is not None and kind == "press":
                    surface = verified_surface.copy()
                    destination[:2] = goal[:2]
                    estimated = surface.tolist()
                track = self.observe_contact(contact.begin_track if self.legacy_feedback else contact.start_surface, surface, kind)
        report = {"operation": kind or operation, "estimated_contact_xyz_m": estimated if self.contact_execution else None,
                  "source_step": step, "arm": params["arm"], "requested_xyz_m": goal.tolist(),
                  "commanded_xyz_m": destination.tolist(), "reference": reference, "measurements": measurements,
                  "perception_status": status, "view_rechecks": followup}
        report["pixel_part"] = pixel
        report["pixel_association"] = association
        if surface_observation is not None:
            report["surface_observation"] = surface_observation
        if any(view.get("status") == "restore_failed" for view in followup):
            self.publish({**report, "motion_status": "not_executed"})
            raise PrecisionEvidenceConflict("The observation arm did not restore its pose. Inspect the scene before moving.")
        if status == "conflict":
            self.publish({**report, "motion_status": "not_executed"})
            raise PrecisionEvidenceConflict("Close approach has conflicting RGB localization. Inspect the target and reobserve.")
        clip = None
        lift_target = self.lift_targets.get(id(reference))
        if kind and not self.legacy_feedback and reference:
            from .multiview_lift import LiftEvidence
            clip = LiftEvidence.begin(self.primitives,surface)
        result = self.motion_with_frames(original, destination.tolist(), params, track, clip=clip)
        if kind and not result.ik_error and result.steps_used:
            self.pending[params["arm"]] = {"kind": kind, "point": surface, "track": track, "multiview": clip, "pixel_part": pixel,
                                           "lift_target": lift_target,
                                           "target": reference["target"] if reference else None,
                                           "identity_query": reference.get("identity_query") if reference else None,
                                           "step": step, "down_peak": getattr(track, "peak", 0.), "down": self.observe_contact(contact.displacement, track)
                                           if self.legacy_feedback and kind == "press" else None}
        error = float(np.linalg.norm(np.asarray(result.final_xyz) - destination))
        motion = ("incomplete" if result.blocked or result.ik_error or not result.reached
                  else "at_tolerance" if error <= TCP_TOLERANCE_M else "outside_tolerance")
        self.publish({**report, "motion_status": motion, "tcp_error_m": error,
                      "after_step": self.robo.state().step, "final_xyz_m": list(result.final_xyz),
                      "native_reached": result.reached, "steps_used": result.steps_used})
        return result

    def publish(self, report):
        self.reports.append(report)
        self.phases.event("precision_execution", **report)

    def handoff(self):
        return list(self.reports)


def select_wrist_pose(arm, initial, holder, stationary, seed, *, score_view=None, step_budget=None,
                      near_views=False):
    """Choose a visible, reachable overhead or oblique pose on the idle arm's side."""
    side = -1. if arm == "left" else 1.
    anchors = np.array([t[:3, 3] for t in kin.frames(holder, stationary.joints)[2:]]
                       + [stationary.tcp_pos])
    home = kin.fk(arm, initial.joints)
    home[:3, 3] = initial.tcp_pos
    options = []
    offsets = ((.055, -.035, .17), (.10, -.045, .20), (.04, .025, .21))
    if score_view is not None:
        offsets += ((.07, -.11, .12), (.10, -.14, .13), (.16, -.09, .12),
                    (.19, -.04, .13), (.17, .04, .13), (.11, -.19, .15))
    regular = len(offsets)
    if near_views:
        offsets += ((.02, -.04, .11), (.05, -.07, .11), (.08, -.03, .10),
                    (.06, .02, .11), (.045, -.095, .12), (.105, -.055, .10))
    for index, (dx, dy, height) in enumerate(offsets):
        oblique = 3 <= index < regular
        low = index >= regular
        xyz = np.array([seed[0] + side * dx, seed[1] + dy, max(.90 if oblique or low else .94, seed[2] + height)])
        aim = float(np.degrees(np.arctan2(xyz[2] - seed[2], np.hypot(dx, dy))))
        pitches = (aim - 25., aim - 35.) if oblique else (90., 70.)
        for pitch in pitches:
            yaw = float(np.degrees(np.arctan2(xyz[0] - seed[0], seed[1] - xyz[1]))) if pitch < 90 else initial.yaw
            rotation = kin.orientation(pitch, yaw, 0.)
            flange = xyz - kin.TCP_OFFSET * rotation[:, 0]
            view = sight.wrist_view([*flange, *kin.quat_wxyz(rotation)])
            row, col, depth = view.project(seed)
            edge = min(row, col, view.shape[0] - row, view.shape[1] - col)
            if depth <= 0 or edge < 30:
                continue
            goal = np.eye(4)
            goal[:3, :3], goal[:3, 3] = rotation, xyz
            value = score_view(view) if score_view is not None else float(edge) / max(float(depth), .05)
            if value is not None:
                options.append((-value, xyz.tolist(), pitch, yaw, goal))
    options.sort(key=lambda item: item[0])
    candidates = options if near_views else options[:6 if score_view is not None else 4]
    for _, xyz, pitch, yaw, goal in candidates:
        going, error = kin.line_path(arm, initial.joints, goal)
        if error or not going:
            continue
        back, error = kin.line_path(arm, going[-1], home)
        if error or not back:
            continue
        motion = (*going, *back)
        if step_budget is not None:
            motion = (*tools._followable(initial.joints, going), *tools._followable(going[-1], back))
            if len(motion) + 2 * tools.SETTLE_ACTIONS > step_budget:
                continue
        clear = True
        for joints in motion:
            moving = np.array([frame[:3, 3] for frame in kin.frames(arm, joints)[2:]]
                              + [kin.tcp(kin.fk(arm, joints))])
            if np.min(np.linalg.norm(moving[:, None] - anchors, axis=2)) < .09:
                clear = False
                break
        if clear:
            return xyz, pitch, yaw
    return None
