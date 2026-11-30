"""Task-independent local interaction planning in the existing PoS execution loop."""
from contextlib import contextmanager
from dataclasses import replace
from time import monotonic

import cv2
import numpy as np

from . import sam3_grasp
from .contact_features import observer_pose, candidate_mating_poses
from .feature_alignment import feature_goal
from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools
from .interaction_observation import FeatureObserver, ask_frames, describe, pixel, choose_instance, contact_intent
from .interaction_state import InteractionState, contact_margin
from .interaction_perception import CloseObservation


class InteractionPending(RuntimeError):
    """Current evidence requires a different action before this dependent command."""


def grasp_options(target, hand, grasp_xyz=None):
    """At most twelve geometric proposals; no object category or layout lookup."""
    points = np.asarray(target.surface)
    xy = points[:, :2] - np.mean(points[:, :2], axis=0)
    _, vectors = np.linalg.eigh(xy.T @ xy)
    axis = vectors[:, -1]
    yaw = float(np.degrees(np.arctan2(axis[1], axis[0])) + 90.)
    center = np.array(target.center, dtype=float)
    # A visible material point is not the center between two finger contacts.
    # Keep the native contact height; use a part proposal only for a bounded lateral choice.
    if grasp_xyz is not None:
        lateral = np.asarray(grasp_xyz)[:2] - center[:2]
        if np.linalg.norm(lateral) <= .015:
            center[:2] += lateral
    span = min(.015, float(np.ptp(xy @ axis)) / 5)
    # Preserve a currently reachable orientation as well as the geometric axes.
    yaws = list(dict.fromkeys([float(getattr(hand, 'yaw', yaw)), yaw, yaw + 90., yaw - 90.]))
    for offset in (0., -span, span):
        for candidate_yaw in yaws:
            xyz = center + np.r_[axis * offset, 0.]
            xyz[2] = max(kin.TABLE_Z + .015, xyz[2])
            rotation = kin.orientation(90., candidate_yaw, 0.)
            projected = (points - xyz) @ rotation[:, 1]
            width = float(np.quantile(projected, .95) - np.quantile(projected, .05))
            if .008 <= width <= .095 and xyz[2] >= kin.TABLE_Z + .012:
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = rotation, xyz
                yield pose, width


def functional_region_clear(pose, width, feature):
    """Test the finger solids and palm, keeping the free space BETWEEN fingers free."""
    center = np.asarray(feature['xyz_m'])
    direction = feature.get('axis')
    offsets = [0.] if direction is None else np.linspace(-.03, .03, 7)
    points = np.array([center if direction is None else center + float(t) * np.asarray(direction) for t in offsets])
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    radius = float(feature.get('radius_m') or .003) + float(feature.get('sigma_m', .002))
    # Two thin fingers, not a solid box filling the grasp cavity.
    finger = ((local[:, 0] >= -.055 - radius) & (local[:, 0] <= .010 + radius)
              & (np.abs(np.abs(local[:, 1]) - (width / 2 + .004)) <= .006 + radius)
              & (np.abs(local[:, 2]) <= .009 + radius))
    palm = ((local[:, 0] >= -.10 - radius) & (local[:, 0] <= -.055 + radius)
            & (np.abs(local[:, 1]) <= .065 + radius) & (np.abs(local[:, 2]) <= .018 + radius))
    return not bool(np.any(finger | palm))


def observation_score(view, points, measured, initial_tcp):
    """Prefer pixel sensitivity to the unresolved relative position and opening normal."""
    points = np.asarray(points)
    row, col, depth = view.project(points)
    resolution = float(np.mean(view.fx / np.maximum(depth, .06)))
    head_rays = points - sight.head_view().pos
    rays = points - view.pos
    head_rays /= np.linalg.norm(head_rays, axis=1, keepdims=True)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    parallax = float(np.mean(np.linalg.norm(np.cross(head_rays, rays), axis=1)))
    source, destination = (measured.get(k, {}) for k in ('source', 'destination'))
    normal = destination.get('axis')
    if normal is not None and source.get('xyz_m') is not None and destination.get('xyz_m') is not None:
        normal = np.asarray(normal)
        error = np.subtract(source['xyz_m'], destination['xyz_m'])
        lateral = error - normal * np.dot(error, normal)
        if np.linalg.norm(lateral) > .001:
            lateral /= np.linalg.norm(lateral)
            a, b, _ = view.project(points + .005 * lateral)
            resolution += 40. * float(np.mean(np.hypot(a - row, b - col)))
    for feature in (source, destination):
        if feature.get('kind') == 'opening' and feature.get('axis') is not None:
            resolution *= .5 + .5 * abs(np.dot(rays[0], feature['axis']))
    travel = float(np.linalg.norm(view.pos - initial_tcp))
    return resolution * (.2 + parallax) / (1. + travel)


class InteractionLoop:
    def __init__(self, recovery, precision, instruction, *, selection_scope='specific'):
        self.recovery, self.precision = recovery, precision
        self.robo, self.kit = recovery.robo, recovery.kit
        self.scene = recovery.scene
        self.instruction = instruction
        self.selection_scope = selection_scope
        self.observer = FeatureObserver(self)
        self.current = None
        self.sequence = 0
        self.busy = False
        self.reports = []
        self.model_calls = 0
        self.vision_seconds = 0.
        self.last_prepare_step = None
        self.last_prepare_error = None
        self.intent = None
        self.measurement_cache = {}
        self.last_release = None
        self.bound_staging = None
        self.close_observation = None
        self.new_close_arm = None
        self.short_lift_pending = None
        self.robo.prepare_interaction = self.kit._globals["prepare_interaction"] = self.prepare

    def ask(self, images, prompt):
        if self.model_calls >= 16:
            raise InteractionPending("interaction_model_budget_exhausted")
        remaining = getattr(self.kit, "interaction_remaining_s", lambda: 25.)()
        if remaining <= 2:
            raise InteractionPending("interaction_deadline")
        self.model_calls += 1
        started = monotonic()
        try:
            answer = ask_frames(images, prompt, timeout=min(25., remaining))
            self.recovery.phases.event('interaction_visual_answer', prompt=prompt, answer=answer)
            return answer
        finally:
            self.vision_seconds += monotonic() - started

    def publish(self, reason, **extra):
        if self.current is not None and getattr(self, 'belief', None) is not None:
            self.belief.record(self.current, self.observer.primitives.env.get_status()['step'],
                               'event', {'reason': reason, **extra}, source='public_execution')
        if self.current is not None:
            self.current.reason = reason
        report = {**(self.current.receipt() if self.current else {}), "reason": reason,
                  "model_calls": self.model_calls, "vision_seconds": self.vision_seconds, **extra}
        if self.current is not None and getattr(self, 'belief', None) is not None:
            if self.belief.stage != 'shadow':
                report['perception_belief'] = self.belief.receipt(self.current)
            else:
                self.recovery.phases.event('perception_belief_shadow',
                                            report=self.belief.receipt(self.current))
        self.reports.append(report)
        self.recovery.phases.event("interaction_loop", report=report)
        return report

    @contextmanager
    def internal(self):
        previous = self.busy
        self.busy = True
        try:
            yield
        finally:
            self.busy = previous

    def prepare(self, instruction=None, *, approach=None):
        instruction = instruction or self.instruction
        if self.current is not None:
            if self.current.instruction != instruction:
                raise InteractionPending("Finish or release the bound interaction before changing its instruction")
            return self.current.receipt()
        step, obs, images = self.observer.snapshot()
        if self.last_prepare_step == step and self.last_prepare_error:
            raise InteractionPending(self.last_prepare_error)
        self.last_prepare_step = step
        try:
            with self.internal():
                head = images['cam_head']
                semantic_instruction = instruction
                if approach is not None:
                    # Couple semantic selection to the executor's proposed
                    # approach, rather than independently choosing another item.
                    # The line is a search corridor, not a measured contact point.
                    head = head.copy()
                    z = np.linspace(kin.TABLE_Z, max(kin.TABLE_Z + .02, approach[2]), 24)
                    corridor = np.c_[np.full(len(z), approach[0]), np.full(len(z), approach[1]), z]
                    rows, cols, depth = sight.head_view().project(corridor)
                    visible = (depth > 0) & (rows >= 0) & (rows < head.shape[0]) & (cols >= 0) & (cols < head.shape[1])
                    points = np.rint(np.c_[cols[visible], rows[visible]]).astype(np.int32)
                    if len(points) >= 2:
                        cv2.polylines(head, [points], False, (255, 30, 200), 2)
                        semantic_instruction += (' The executor has proposed an approach along the magenta '
                            'vertical corridor. Keep its intended instance when it matches the instruction; '
                            'do not independently choose another similar instance. The line is only an '
                            'approach hint, not object material or measured geometry.')
                belief = getattr(self, 'belief', None)
                intent = (contact_intent(instruction, self.ask, metric_requirements=True)
                          if belief is not None and belief.enabled('relations')
                          else contact_intent(instruction, self.ask))
                self.intent = intent
                description = describe({'cam_head': head}, semantic_instruction, self.ask, intent=intent)
                if belief is not None and belief.enabled('relations') and intent.get('minimum_lift_m') is not None:
                    description['minimum_lift_m'] = intent['minimum_lift_m']
                adapter = self.kit.evidence_adapter
                proposal = adapter._ground_for_perception("locate_candidate", description["target"], "cam_head", .2)
                bindings = proposal.result.get("binding_ids") or []
                candidates = proposal.result.get("candidates") or []
                if not bindings or not candidates:
                    raise InteractionPending("target_not_segmented")
                masks = [adapter._current_candidate(bindings[0], c["number"])[2].astype(bool) for c in candidates]
                index = choose_instance(images['cam_head'], masks, [c['number'] for c in candidates],
                                        description['target'], pixel(description.get('target_xy'),
                                                                     images['cam_head'].shape), self.ask)
                if index is None:
                    raise InteractionPending("target_choice_ambiguous")
                binding = {"binding_id": bindings[0], "candidate_number": candidates[index]["number"],
                           "camera": "cam_head", "source_step": step}
                geometry = self.robo.locate_candidate(bindings[0], binding["candidate_number"])
                if not geometry.found or geometry.center_xyz is None:
                    raise InteractionPending("initial_target_geometry_missing")
                targets = list(self.recovery.perception.targets)
                if not targets:
                    raise InteractionPending("initial_instance_binding_missing")
                target, self.bound_staging = targets[-1]
                self.sequence += 1
                self.current = InteractionState(f"interaction_{self.sequence}", instruction, description, binding, target)
                belief = getattr(self, 'belief', None)
                if belief is not None:
                    belief.active_instance = self.current.reference
                    if belief.enabled('geometry'):
                        try:
                            self.scene.capture_local_surface(target)
                        except (ValueError, RuntimeError, cv2.error) as exc:
                            self.publish('local_surface_unresolved', error=str(exc))

                if description.get('reference'):
                    proposal = adapter._ground_for_perception('locate_candidate', description['reference'], 'cam_head', .2)
                    refs = proposal.result.get('binding_ids') or []
                    choices = proposal.result.get('candidates') or []
                    masks = [adapter._current_candidate(refs[0], c['number'])[2].astype(bool)
                             for c in choices] if refs else []
                    picked = choose_instance(images['cam_head'], masks, [c['number'] for c in choices],
                                             description['reference'], pixel(description.get('reference_xy'),
                                                                            images['cam_head'].shape), self.ask) if masks else None
                    if picked is not None:
                        self.robo.locate_candidate(refs[0], choices[picked]['number'])
                        candidates = list(self.recovery.perception.targets)
                        if candidates and candidates[-1][0].query == description['reference']:
                            self.current.reference_target = candidates[-1][0]
                self.last_prepare_error = None
                reference = self.current.reference_target
                if belief is not None and belief.enabled('geometry') and reference is not None:
                    try:
                        self.scene.capture_local_surface(reference, role='support')
                    except (ValueError, RuntimeError, cv2.error) as exc:
                        self.publish('support_surface_unresolved', error=str(exc))
                return self.publish("prepared", target_geometry={"center_xyz_m": list(geometry.center_xyz),
                                                                 "top_z_m": geometry.top_z},
                                    reference_geometry=({'center_xyz_m': list(reference.center),
                                                         'top_z_m': reference.top_z,
                                                         'meaning': 'object envelope, not the contact feature'}
                                                        if reference is not None else None))
        except (ValueError, RuntimeError, OSError) as exc:
            self.last_prepare_error = str(exc)
            self.publish("preparation_unresolved", detail=str(exc))
            raise InteractionPending(str(exc)) from exc

    def refresh(self):
        state = self.current
        step = self.observer.primitives.env.get_status()['step']
        belief = getattr(self, 'belief', None)
        cache_key = belief.key(state, step) if belief is not None else step
        if state.measured_step == step and (belief is None or
                getattr(state, '_measurement_key', None) == cache_key):
            return state.measurements
        state._measurement_key = cache_key
        if cache_key in self.measurement_cache:
            measured = self.measurement_cache[cache_key]
        else:
            measured = self.observer.measure(state)
            self.measurement_cache[cache_key] = measured
            if len(self.measurement_cache) > 16:
                self.measurement_cache.pop(next(iter(self.measurement_cache)))
        if belief is not None:
            belief.record(state, step, 'features', measured)
        if belief is not None and belief.enabled('servo'):
            from .perception_belief import filter_features
            hand = self.robo.state().arm(state.holder) if state.holder else None
            measured = filter_features(belief, state, step, measured, hand)
        state.measurements = measured
        state.measured_step = step if measured.get("status") == "observed" else -1
        feature = measured.get("source", {})
        if state.holder and feature.get("status") == "ok":
            hand = self.robo.state().arm(state.holder)
            local = kin.rot_from_quat(hand.eef_quat).T @ (np.asarray(feature["xyz_m"]) - hand.tcp_pos)
            if state.local_feature is not None:
                drift = float(np.linalg.norm(local - state.local_feature))
                threshold = max(.004, 2 * feature.get("sigma_m", .003))
                state.stability = "slipping" if drift > threshold else "stable"
                measured["relative_drift_m"] = drift
            state.local_feature = local
        if belief is not None and belief.enabled('relations'):
            from .perception_belief import update_relations
            holder = state.holder or getattr(self, 'last_operating_arm', 'left')
            released = self.scene.released.get(holder)
            update_relations(belief, state, step, self.robo.state().arm(holder),
                             released[1] if released else None)
        self.publish("features_observed")
        return measured

    def reobserve(self, arm, *, observer_arm=None):
        """Choose a calibrated side/low/overhead view of the relevant feature pair."""
        state = self.current
        if state.views_used >= 3 or self.scene.spare() < 35:
            return False
        robot = self.robo.state()
        observer = observer_arm or (arm if state.holder is None and robot.arm(arm).gripper >= .90 else
                                    "left" if arm == "right" else "right")
        fixed_arm = 'left' if observer == 'right' else 'right'
        stationary, initial = robot.arm(fixed_arm), robot.arm(observer)
        if initial.gripper < .90:
            return False
        measured = state.measurements
        points = [np.asarray(m["xyz_m"]) for name in ("source", "destination")
                  if (m := measured.get(name, {})).get("status") == "ok"]
        if not points:
            points = [np.asarray(stationary.tcp_pos if state.holder else state.target.center)]
        if measured.get('destination', {}).get('status') != 'ok' and state.reference_target is not None:
            points.append(np.asarray(state.reference_target.center))
        belief = getattr(self, 'belief', None)
        decision_views = belief is not None and belief.enabled('views')
        if decision_views and not any(measured.get(k, {}).get('status') == 'ok'
                                      for k in ('source','destination')):
            surface = belief.instances.get(state.reference, {}).get('surface', {})
            if surface.get('status') in ('partial','measured') and len(surface.get('points', [])):
                points.append(np.mean(surface['points'], axis=0))

        if decision_views and state.identity != 'confirmed' and state.holder:
            hand_point = np.asarray(robot.arm(state.holder).tcp_pos)
            if np.linalg.norm(hand_point-points[0]) > .02:
                points.append(hand_point)
        before_measurement = dict(measured)
        seed = np.mean(points, axis=0)
        def evaluate_view(view):
            if not decision_views:
                return observation_score(view, points, measured, initial.tcp_pos)
            from .perception_belief import decision_view_score
            failed = belief.instances.get(state.reference, {}).get('failed_view_rays', ())
            return decision_view_score(view, points, measured, initial.tcp_pos,
                                       identity=state.identity != 'confirmed', failed_rays=failed)
        fixed = tools._shown(tools._obs(self.observer.primitives))
        candidates = []
        # Reuse the precision executor's reachable overhead/oblique observer
        # search as well as the feature-centric proposals. A feature view need
        # not force the wrist into a low pose on the far side of its workspace.
        from .precision_execution import select_wrist_pose
        def score_native_view(view):
            rows, cols, depth = view.project(np.asarray(points))
            if np.min(depth) < .06 or np.min(np.r_[rows, cols, view.shape[0]-rows, view.shape[1]-cols]) < 30:
                return None
            hidden = sight.robot_pixels(view, fixed, own=observer, scale=1., between=False)
            if any(hidden[int(round(r)), int(round(c))] for r, c in zip(rows, cols)):
                return None
            return evaluate_view(view)
        native = select_wrist_pose(observer, initial, fixed_arm, stationary, seed,
                                   score_view=score_native_view, step_budget=self.scene.spare()-10,
                                   near_views=True)
        if native is not None:
            xyz, pitch, yaw = native
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = kin.orientation(pitch, yaw, 0.), xyz
            key = ('precision', *np.rint(np.asarray(xyz)/.025).astype(int), round(pitch), round(yaw))
            if key not in state.rejected_views:
                if decision_views:
                    flange = pose.copy()
                    flange[:3,3] -= kin.TCP_OFFSET * flange[:3,0]
                    scored_view = sight.wrist_view([*flange[:3,3], *kin.quat_wxyz(flange[:3,:3])])
                    score = evaluate_view(scored_view)
                    if score is not None and score > 0:
                        candidates.append((-score, key, pose))
                else:
                    candidates.append((float('-inf'), key, pose))
        sign = -1 if observer == "left" else 1
        for dx, dy, dz in ((.18, -.14, .12), (.24, -.06, .04), (.20, -.12, -.08),
                           (.12, -.21, .07), (.14, .10, .13), (.08, -.10, .22)):
            for roll in (0., 180.):
                camera = seed + [sign * dx, dy, dz]
                if camera[2] < kin.TABLE_Z + .075:
                    continue
                pose = observer_pose(camera, seed, roll)
                if pose is None:
                    continue
                key = tuple(np.rint(camera / .025).astype(int)) + (roll,)
                if key in state.rejected_views:
                    continue
                flange = pose.copy()
                flange[:3, 3] -= kin.TCP_OFFSET * flange[:3, 0]
                view = sight.wrist_view([*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])])
                rows, cols, depths = view.project(np.asarray(points))
                if np.min(depths) < .06 or np.min(np.r_[rows, cols, view.shape[0]-rows, view.shape[1]-cols]) < 30:
                    continue
                occluded = sight.robot_pixels(view, fixed, own=observer, scale=1., between=False)
                if any(occluded[int(round(r)), int(round(c))] for r, c in zip(rows, cols)):
                    continue
                score = evaluate_view(view)
                if score is None or (decision_views and score <= 0):
                    continue
                candidates.append((-score, key, pose))
        for _, key, pose in sorted(candidates, key=lambda row: row[0]):
            home = np.eye(4)
            home[:3, :3], home[:3, 3] = kin.rot_from_quat(initial.eef_quat), initial.tcp_pos
            plan = self.scene.plan(observer, initial.joints, (pose, home), robot)
            if plan is None or plan[1] + 10 > self.scene.spare():
                continue
            state.rejected_views.add(key)
            if not state.consume("view"):
                return False
            with self.internal():
                moved = self.scene.move_pose(observer, pose, self.robo.OPEN)
                if moved:
                    state.invalidate("active_camera_motion")
                    self.refresh()
                    if state.holder:
                        self.confirm_identity(arm)
                    restored = True  # All subsequent paths are planned from the new observer pose.
                else:
                    restored = self.scene.move_pose(observer, home, self.robo.OPEN)
            if decision_views and moved:
                from .perception_belief import note_view
                actual = self.robo.state().arm(observer)
                actual_view = sight.wrist_view([*actual.eef_pos, *actual.eef_quat])
                assessment = note_view(belief, state, actual_view, before_measurement, state.measurements)
                self.publish('active_view_information', **assessment)
            self.publish("active_view", moved=bool(moved), observer_ready=bool(restored),
                         returned_home=bool(not moved and restored), observer=observer)
            if not restored:
                raise InteractionPending("observation_pose_not_restored")
            # Features are current only if the holder stayed still; next measurement uses a fresh snapshot.
            if np.linalg.norm(np.subtract(self.robo.state().arm(fixed_arm).tcp_pos, stationary.tcp_pos)) > .002:
                state.invalidate("holding_arm_changed_during_view")
                return False
            return bool(moved)
        self.publish("no_informative_reachable_view")
        return False

    def confirm_identity(self, arm):
        state = self.current
        closed = self.recovery.perception.closed.get(arm)
        start = self.recovery.perception.carried.get(arm) or (closed[0] if closed else None)
        if start is None:
            start = getattr(self, 'close_observation', None)
        if start is None or start.target is None:
            return
        hand = self.robo.state().arm(arm)
        rotation = kin.rot_from_quat(hand.eef_quat) @ kin.rot_from_quat(start.hand.eef_quat).T
        reading = sam3_grasp.verify_lift(self.observer.primitives, start.target, start.before,
                                       np.subtract(hand.tcp_pos, start.hand.tcp_pos),
                                       hand.gripper > tools.HOLD_MIN_OPENING, arm, start.staging,
                                       rotation=rotation, start_tcp=np.asarray(start.hand.tcp_pos))
        belief = getattr(self, 'belief', None)
        if belief is not None and belief.enabled('geometry'):
            decision = belief.identity(state, self.observer.primitives.env.get_status()['step'],
                                       reading, source='reobservation')
            reading = {**reading, 'status': decision['status'], 'identity_belief': decision}
        if reading['status'] == 'confirmed':
            state.identity = 'confirmed'
            self.recovery.perception.carried[arm] = start
        elif reading['status'] == 'stationary':
            state.identity = 'stationary'
        self.publish('identity_reobserved', evidence=reading)

    def restage(self, params, reason):
        state = self.current
        if state.identity != 'confirmed' or not state.consume('restage'):
            raise InteractionPending('restage_identity_or_budget_unavailable')
        self.publish('restage_requested', trigger=reason)
        source = self.refresh().get('source', {})
        start = self.recovery.perception.carried.get(params['arm'])
        if start is None or (state.description.get('keep_free') and source.get('status') != 'ok'):
            raise InteractionPending('regrasp_contact_evidence_unresolved')
        hand = self.robo.state().arm(params['arm'])
        old_rotation = kin.rot_from_quat(start.hand.eef_quat)
        current_rotation = kin.rot_from_quat(hand.eef_quat)
        source_local = (current_rotation.T @ (np.asarray(source['xyz_m']) - hand.tcp_pos)
                        if source.get('status') == 'ok' else None)

        def free_contact(candidate, release):
            if not state.description.get('keep_free'):
                return True
            point = release[:3, 3] + old_rotation @ source_local
            moved = {**source, 'xyz_m': point.tolist()}
            if source.get('axis') is not None:
                moved['axis'] = (old_rotation @ current_rotation.T @ np.asarray(source['axis'])).tolist()
            width = float(np.ptp(start.target.surface @ candidate[:3, 1]))
            return functional_region_clear(candidate, width, moved)

        def alternatives(release):
            shift = release[:3, 3] - start.hand.tcp_pos
            relocated = replace(start.target, center=tuple(np.asarray(start.target.center) + shift),
                                surface=start.target.surface + shift)
            return [pose for pose, _ in grasp_options(relocated, hand)]

        with self.internal():
            report = self.scene.continue_transport(params, reason=reason, accept_grasp=free_contact,
                                                   regrasp_candidates=alternatives)
        if report is None:
            self.publish('restage_not_supported', trigger=reason)
            raise InteractionPending('no_supported_staging_plan')
        state.invalidate('restage')
        state.local_feature = None
        state.contact = None
        state.requires_restage = None
        state.approach_axis = None
        state.entry_observed = False
        state.identity = 'confirmed' if report['status'] == 'continuation_reached' else 'unknown'
        if state.identity == 'confirmed':
            carried = self.recovery.perception.carried.get(params['arm'])
            if carried is not None:
                state.target = carried.target
        self.publish('restage_result', report=report)
        raise InteractionPending('changed_grasp_review_new_pose')

    def choose_grasp(self, arm, proposed=None):
        state = self.current
        try:
            readings = (self.refresh() if state.target.views < 2 or state.description.get("keep_free")
                        and state.description.get("relation") in ("align", "pass_through")
                        else state.measurements)
        except (OSError, RuntimeError, ValueError) as exc:
            readings = {}
            self.publish('auxiliary_features_unavailable_native_grasp_preserved', detail=str(exc))
        grasp = readings.get("grasp", {})
        source, destination = (readings.get(name, {}) for name in ("source", "destination"))
        # Missing future contact geometry does not invalidate a reliable current grasp.
        if state.target.views < 2:
            if self.reobserve(arm):
                readings = state.measurements
                grasp, source, destination = (readings.get(name, {}) for name in ("grasp", "source", "destination"))
        robot = self.robo.state()
        hand = robot.arm(arm)
        options, staging_options, reasons = [], [], []
        relation_known = (source.get('status') == 'ok' and destination.get('status') == 'ok'
                          and source.get('axis') is not None and destination.get('axis') is not None)
        state.continuation_assessment = 'measured' if relation_known else 'unknown'
        if proposed is not None and state.target.views >= 2 and not relation_known:
            # No measured continuation conflict: leave pose and reachability refinement
            # entirely to the existing precision executor, including its height clamp.
            pose, _ = tools._target(arm, hand.joints, proposed['xyz'], proposed.get('pitch'),
                                    proposed.get('yaw'), proposed.get('roll'))
            state.contact = {'xyz_m': pose[:3, 3].tolist(),
                             'angles_deg': list(kin.angles(pose[:3, :3])),
                             'geometry_source': 'native'}
            self.publish('native_grasp_preserved')
            return state.contact
        # The original geometry remains the default. A single visible surface point cannot
        # replace a grasp center or prove that a different grasp is better.
        proposals = [(p, w, False) for p, w in grasp_options(state.target, hand)]
        if proposed is not None:
            original, _ = tools._target(arm, hand.joints, proposed['xyz'], proposed.get('pitch'),
                                        proposed.get('yaw'), proposed.get('roll'))
            width = getattr(state.target, 'width', None)
            if width is None:
                width = float(np.ptp(state.target.surface @ original[:3, 1]))
            if .008 <= width <= .095:
                proposals.insert(0, (original, width, True))
        for pose, width, original_proposal in proposals:
            hover = pose.copy()
            hover[:3, 3] -= .075 * pose[:3, 0]
            basic = self.scene.plan(arm, hand.joints, (hover, pose, hover), robot)
            if basic is None:
                reasons.append('grasp_or_retreat_path_unreachable')
                continue
            # A temporary grasp is allowed only with measured continuation geometry.
            if source.get('status') == 'ok' and destination.get('status') == 'ok':
                virtual = type('Hand', (), {'tcp_pos': pose[:3, 3], 'eef_quat': kin.quat_wxyz(pose[:3, :3])})()
                if source.get('axis') is not None and destination.get('axis') is not None:
                    goals = candidate_mating_poses(virtual, source['xyz_m'], source['axis'],
                                                   destination['xyz_m'], destination['axis'], [.04])
                    if goals:
                        staging_options.append(((basic[1],), pose, width, goals[0][0]))
            free_distance = .1
            if (source.get("status") == "ok" and source.get('kind') in ('axis', 'opening')
                    and state.description.get("keep_free")):
                local = pose[:3, :3].T @ (np.asarray(source["xyz_m"]) - pose[:3, 3])
                free_distance = float(np.linalg.norm(local))
                if not functional_region_clear(pose, width, source):
                    reasons.append("functional_region_occupied")
                    continue
            legs = [hover, pose, hover]
            if state.description["relation"] != "lift" and relation_known:
                virtual = type("Hand", (), {"tcp_pos": pose[:3, 3], "eef_quat": kin.quat_wxyz(pose[:3, :3])})()
                axis = destination.get("axis")
                if axis is not None:
                    goals = candidate_mating_poses(virtual, source["xyz_m"], source.get("axis") or axis,
                                                   destination["xyz_m"], axis, [.04, .015, .04])
                    continuation = next((g for g in goals if self.scene.plan(arm, hand.joints, (*legs, *g), robot)), None)
                    if continuation is None:
                        reasons.append("continuation_unreachable")
                        continue
                    legs += continuation
                elif state.description["relation"] != "place_on":
                    reasons.append("continuation_axis_unresolved")
                    continue
                else:
                    end = pose.copy()
                    end[:3, 3] += np.subtract(destination["xyz_m"], source["xyz_m"]) + [0., 0., .015]
                    retreat = end.copy()
                    retreat[2, 3] += .075
                    legs += [retreat, end, retreat]
            plan = self.scene.plan(arm, hand.joints, legs, robot)
            if plan is not None:
                displacement = float(np.linalg.norm(pose[:3, 3] - np.asarray(state.target.center)))
                options.append(((0 if original_proposal else 1, -free_distance, displacement, plan[1]),
                                pose, width, original_proposal))
            else:
                reasons.append('grasp_or_retreat_path_unreachable')
        if not options:
            if staging_options and state.restages_used == 0 and self.scene.spare() >= 150:
                _, best, width, goal = min(staging_options, key=lambda row: row[0])
                used_original = False
                state.requires_restage = 'grasp_prevents_continuation'
                state.continuation_goal = goal
                self.publish('temporary_grasp_for_restage', candidate_rejections=reasons)
            else:
                self.publish("no_supported_continuing_grasp", candidate_rejections=reasons)
                return None
        else:
            _, best, width, used_original = min(options, key=lambda row: row[0])
        state.contact = {"xyz_m": best[:3, 3].tolist(), "angles_deg": list(kin.angles(best[:3, :3])),
                         "width_m": width, "source_step": self.observer.primitives.env.get_status()['step'],
                         "geometry_source": ('native' if not relation_known and (used_original or proposed is None)
                                             else 'continuation_filtered')}
        self.publish("grasp_selected", feasible_candidates=len(options))
        return state.contact

    def adopt_native_selection(self, params):
        """Fall back to the original selected instance if auxiliary semantics are unavailable."""
        if 'xyz' not in params:
            return False
        ranked = sorted((float(np.linalg.norm(np.subtract(t.center[:2], params['xyz'][:2]))), i)
                        for i, (t, _) in enumerate(self.recovery.perception.targets))
        if not ranked or ranked[0][0] > .06 or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .018):
            return False
        target, staging = list(self.recovery.perception.targets)[ranked[0][1]]
        if target.views < 2:
            return False
        self.sequence += 1
        description = dict(target=target.query, reference=None, relation='unknown', keep_free=None,
                           source_feature={'kind': 'point', 'description': target.query},
                           destination_feature={'kind': 'point', 'description': 'unresolved'})
        if getattr(self, 'intent', None) is not None:
            description.update({k: self.intent[k] for k in ('relation', 'source_feature', 'destination_feature')})
        self.current = InteractionState(f'interaction_{self.sequence}', self.instruction, description,
                                        {'source': 'original_OpenVL_selection', 'source_step': target.step}, target)
        self.bound_staging = staging
        self.publish('native_selection_preserved_after_auxiliary_failure')
        return True

    def native_support_ready(self, arm, measured):
        """Reuse the existing geometry for a broad support placement; never for a narrow passage."""
        state = self.current
        if state.description['relation'] != 'place_on' or state.stability == 'slipping':
            return False
        start = self.recovery.perception.carried.get(arm)
        reference = state.reference_target
        if start is None or reference is None or min(start.target.views, reference.views) < 2:
            return False
        # A supported object and the fingers can hide the support at the moment
        # of release. Missing pixels do not contradict the existing native geometry.
        # A positively measured displacement does contradict it.
        observed = measured.get('destination', {})
        if (observed.get('status') == 'ok' and observed.get('xyz_m') is not None
                and np.linalg.norm(np.subtract(observed['xyz_m'][:2], reference.center[:2])) > .025):
            return False
        hand = self.robo.state().arm(arm)
        if not tools.HOLD_MIN_OPENING < hand.gripper < .9:
            return False
        rotation = kin.rot_from_quat(hand.eef_quat) @ kin.rot_from_quat(start.hand.eef_quat).T
        if rotation[2, 2] < .97:
            return False
        center = sam3_grasp.carried_surface(np.asarray(start.target.center),
                                           np.subtract(hand.tcp_pos, start.hand.tcp_pos), rotation,
                                           np.asarray(start.hand.tcp_pos))
        half_height = start.target.top_z - start.target.center[2]
        radius = .5 * min(np.ptp(reference.surface[:, :2], axis=0))
        gap = center[2] - half_height - reference.top_z
        return bool(.003 <= half_height <= .10 and radius > .010
                    and np.linalg.norm(center[:2] - np.asarray(reference.center[:2])) <= min(.015, radius - .004)
                    and -.004 <= gap <= .025)

    def bind_approach_instance(self, xyz):
        """Honor an allowed executor choice before the first grasp, using live geometry.

        An arbitrary-instance instruction does not authorize the auxiliary
        observer to impose a different instance on an already chosen approach.
        Specific targets and any established grasp remain immutable.
        """
        state = self.current
        intent = getattr(self, 'intent', None) or {}
        query = intent.get('object_query')
        if (getattr(self, 'selection_scope', 'specific') != 'any_matching' or not isinstance(query, str) or not query.strip()
                or state.identity != 'selected' or state.holder is not None or state.released_step is not None
                or state.regrasp_origin is not None):
            return False
        xyz = np.asarray(xyz)
        if xyz[2] > state.target.top_z + .025 or np.linalg.norm(xyz[:2] - state.target.center[:2]) <= .085:
            return False
        with self.internal():
            adapter = self.kit.evidence_adapter
            proposal = adapter._ground_for_perception('locate_candidate', query, 'cam_head', .2)
            bindings = proposal.result.get('binding_ids') or []
            choices = proposal.result.get('candidates') or []
            if not bindings:
                return False
            matches = []
            for choice in choices:
                geometry = self.robo.locate_candidate(bindings[0], choice['number'])
                if not geometry.found or geometry.center_xyz is None or getattr(geometry, 'views', 0) < 2:
                    continue
                distance = float(np.linalg.norm(xyz[:2] - np.asarray(geometry.center_xyz)[:2]))
                targets = list(self.recovery.perception.targets)
                if distance <= .060 and targets and targets[-1][0].query == query:
                    matches.append((distance, choice['number'], targets[-1]))
            matches.sort(key=lambda item: item[0])
            if not matches or len(matches) > 1 and matches[1][0] - matches[0][0] < .018:
                return False
            _, number, (target, staging) = matches[0]
            previous = list(state.target.center)
            state.target, self.bound_staging = target, staging
            state.binding = dict(binding_id=bindings[0], candidate_number=number, camera='cam_head',
                                 source_step=target.step, source='executor_approach_live_RGB')
            state.description = {**state.description, 'target': query}
            state.contact = None
            state.measurements = {}
            self.measurement_cache.clear()
            state.invalidate('executor_instance_bound_before_grasp')
            self.publish('executor_instance_bound_before_grasp', previous_center_xyz_m=previous,
                         target_geometry={'center_xyz_m': list(target.center), 'top_z_m': target.top_z})
            return True

    def before(self, name, params):
        if self.busy:
            return False
        if self.current is None:
            if name == 'set_gripper' and params['gripper'] == self.robo.OPEN:
                return False
            try:
                self.prepare(approach=params.get('xyz'))
            except InteractionPending:
                if not self.adopt_native_selection(params):
                    raise
        state = self.current
        belief = getattr(self, 'belief', None)
        if belief is not None and belief.enabled('relations'):
            from .perception_belief import relation_monitor
            monitor = relation_monitor(belief, state)
            if monitor.complete and not monitor.acknowledged:
                raise InteractionPending('local_relation_confirmed_review_progress_before_next_action')
        if state.terminal_reached:
            raise InteractionPending("local_goal_confirmed_stop_physical_actions_and_finish_success")
        arm = params["arm"]
        self.last_operating_arm = arm
        if arm not in kin.ARMS:
            return False
        hand = self.robo.state().arm(arm)
        if state.released_step is not None and arm in self.scene.released:
            seed, release_hand, _ = self.scene.released[arm]
            state.target = seed
            if (name == 'move_to' and hand.gripper >= .9
                    and np.linalg.norm(np.subtract(hand.tcp_pos, release_hand.tcp_pos)) >= .06
                    and np.linalg.norm(np.subtract(params['xyz'][:2], seed.center[:2])) < .085
                    and params['xyz'][2] <= seed.top_z + .025):
                with self.internal():
                    result = self.scene.measure_placed_target(arm, consume_view=lambda: state.consume("view"))
                if result['status'] != 'measured':
                    raise InteractionPending('released_target_height_unresolved')
                state.target = self.recovery.perception.targets[-1][0]
                self.bound_staging = tools._obs(self.observer.primitives)
                if 'regrasp_xyz_m' in result:
                    state.contact = {'xyz_m': result['regrasp_xyz_m'],
                                     'angles_deg': result['regrasp_angles_deg'],
                                     'source_step': self.observer.primitives.env.get_status()['step']}
                else:
                    state.contact = self.choose_grasp(arm)
                    if state.contact is None:
                        raise InteractionPending('rotated_target_needs_new_reachable_grasp')
                state.regrasp_origin = list(state.contact['xyz_m'])
                state.released_step = None
                state.description = {**state.description, 'relation': 'lift'}
                self.publish('placed_target_regrasp_measured')
        # Grip can be embedded in a motion; the same evidence gates apply to both APIs.
        if params["gripper"] == self.robo.OPEN and state.holder == arm:
            if name == 'move_to':
                # Normalize inline release to the same complete stroke and release
                # bookkeeping as the standalone API before any withdrawal starts.
                opened = self.robo.set_gripper(arm, self.robo.OPEN)
                self.publish('inline_release_completed', opening=float(opened.opening))
                raise InteractionPending('release_completed_review_before_dependent_motion')
            self.align(arm, release=True)
        if name == "set_gripper":
            if params["gripper"] == self.robo.CLOSE and hand.gripper > .9:
                if state.contact is None or np.linalg.norm(np.subtract(hand.tcp_pos, state.contact["xyz_m"])) > .012:
                    raise InteractionPending("approach_selected_contact_before_closing")
            return False
        if params["gripper"] == self.robo.CLOSE and hand.gripper > .9:
            if state.contact is None or np.linalg.norm(np.subtract(hand.tcp_pos, state.contact["xyz_m"])) > .012:
                raise InteractionPending("approach_with_open_fingers_before_inline_close")
            # One move_pose step is not a full closing stroke. Complete the normal
            # gripper primitive at the selected contact, then review before lifting.
            closed = self.robo.set_gripper(arm, self.robo.CLOSE)
            self.publish('inline_closure_completed', holding=bool(closed.holding))
            raise InteractionPending('closure_completed_review_before_dependent_motion')
        xyz = np.asarray(params["xyz"], dtype=float)
        if hand.gripper > .9:
            self.bind_approach_instance(xyz)
        if hand.gripper > .9 and np.linalg.norm(xyz[:2] - np.asarray(state.target.center[:2])) < .085:
            if xyz[2] <= state.target.top_z + .025:
                if state.contact is None or state.contact.get('geometry_source') == 'native':
                    contact = self.choose_grasp(arm, proposed=params)
                    if contact is None:
                        raise InteractionPending("grasp_geometry_or_continuation_unresolved")
                params["xyz"] = state.contact["xyz_m"]
                params.update(zip(("pitch", "yaw", "roll"), state.contact["angles_deg"]))
                params["gripper"] = self.robo.OPEN
                self.publish("contact_command_updated")
                return state.contact.get('geometry_source') != 'native'
        if state.holder == arm and params["gripper"] != self.robo.OPEN:
            # Establish identity before a large translation/rotation can remove
            # the selected object from its preclose views. Use the ordinary
            # motion and perception hooks; never infer success from the aperture.
            closed = self.recovery.perception.closed.get(arm) if state.identity != 'confirmed' else None
            if closed and closed[0].target is not None:
                start = closed[0].hand
                rotation = kin.rot_from_quat(hand.eef_quat)
                requested, _ = tools._target(arm, hand.joints, xyz, params.get('pitch'),
                                             params.get('yaw'), params.get('roll'))
                if (np.linalg.norm(xyz - hand.tcp_pos) > .075
                        or kin.rotation_error(rotation, requested[:3, :3]) > 5.):
                    params['xyz'] = [*start.tcp_pos[:2], start.tcp_pos[2] + .055]
                    params.update(pitch=start.pitch, yaw=start.yaw, roll=start.roll, path='line')
                    self.short_lift_pending = arm
                    self.publish('identity_short_lift_before_transport', requested_xyz_m=xyz.tolist())
                    return True
            if state.identity != 'confirmed' and not closed:
                self.confirm_identity(arm)
                if state.identity != 'confirmed':
                    self.reobserve(arm)
                if state.identity != 'confirmed':
                    raise InteractionPending('confirm_selected_object_before_transport')
            if state.requires_restage and state.identity == 'confirmed':
                goal = state.continuation_goal
                self.restage(dict(arm=arm, xyz=goal[:3, 3], gripper=self.robo.KEEP, path='auto',
                                  **dict(zip(('pitch', 'yaw', 'roll'), kin.angles(goal[:3, :3])))),
                             state.requires_restage)
            if state.stability == 'slipping':
                self.restage(params, 'relative_slip')
            destination = state.measurements.get("destination", {})
            near = destination.get("xyz_m")
            # Transport and deliberate coarse rotation must reach the precontact region
            # before a small-error servo can help. Do not intercept them as fine corrections.
            current_rotation = kin.rot_from_quat(hand.eef_quat)
            requested, _ = tools._target(arm, hand.joints, xyz, params.get('pitch'), params.get('yaw'), params.get('roll'))
            local = (np.linalg.norm(xyz - hand.tcp_pos) <= .04
                     and kin.rotation_error(current_rotation, requested[:3, :3]) <= 5.)
            measured_relation = all(state.measurements.get(k, {}).get('status') == 'ok'
                                    for k in ('source', 'destination'))
            needs_servo = state.description['relation'] != 'place_on' or measured_relation
            if near is not None and np.linalg.norm(xyz - near) < .18 and local and needs_servo:
                if self.align(arm):
                    # Limit a permitted entry to the measured axis, preserving lateral alignment.
                    readings = state.measurements
                    axis = np.asarray(readings['destination'].get('axis') or [0., 0., 1.])
                    axis /= np.linalg.norm(axis)
                    hand = self.robo.state().arm(arm)
                    advance = float(np.clip(np.dot(xyz - hand.tcp_pos, axis), -.010, .010))
                    params['xyz'] = (np.asarray(hand.tcp_pos) + advance * axis).tolist()
                    params.update(pitch=hand.pitch, yaw=hand.yaw, roll=hand.roll)
                    return True
                # Correction changed the current frame. Do not replay the caller's old Cartesian target.
                raise InteractionPending("relative_alignment_updated_review_current_pose")
            # Keep the original transport pose. The legacy grasp localizer must not
            # re-localize the support as a grasp target while this arm holds an object.
            # Scoped destination authority still retains its contact/motion tracking.
            return True
        return False

    def align(self, arm, release=False):
        state = self.current
        if state.identity != "confirmed":
            self.reobserve(arm)
            if state.identity != 'confirmed':
                raise InteractionPending("held_instance_unconfirmed")
        if state.description["relation"] in ('lift', 'unknown'):
            if state.description['relation'] == 'unknown':
                self.publish('auxiliary_relation_unknown_native_execution_preserved')
            return
        measured = self.refresh()
        source, destination = (measured.get(name, {}) for name in ("source", "destination"))
        if release and any(item.get('status') != 'ok' for item in (source, destination)):
            if self.native_support_ready(arm, measured):
                self.publish('native_support_relation_prechecked', result_status='release_requires_verification')
                return
        if any(item.get("status") != "ok" for item in (source, destination)):
            if self.reobserve(arm):
                source, destination = (state.measurements.get(name, {}) for name in ("source", "destination"))
        if any(item.get("status") != "ok" for item in (source, destination)):
            raise InteractionPending("contact_features_unresolved")
        if state.stability == "slipping":
            raise InteractionPending("restore_support_and_regrasp")
        axis = destination.get("axis")
        if axis is None and state.description["relation"] == "place_on":
            axis = [0., 0., 1.]
        if axis is None or (state.description["relation"] != "place_on" and source.get("axis") is None):
            raise InteractionPending("contact_axis_unresolved")
        axis = np.asarray(axis, dtype=float)
        axis /= np.linalg.norm(axis)
        delta = np.subtract(source["xyz_m"], destination["xyz_m"])
        if state.approach_axis is not None:
            if np.dot(axis, state.approach_axis) < 0:
                axis = -axis
        elif delta @ axis < 0:
            axis = -axis
        if state.approach_axis is None:
            state.approach_axis = axis.copy()
        lateral = float(np.linalg.norm(delta - axis * (delta @ axis)))
        allowed = .008 if state.description["relation"] == "place_on" else contact_margin(source, destination)
        axial = float(delta @ axis)
        if release:
            seated = (state.entry_observed and axial <= 0. and abs(axial) <= .06
                      if state.description['relation'] == 'pass_through' else abs(axial) <= .010)
            if allowed is None or allowed <= 0 or lateral > allowed or not seated:
                raise InteractionPending("release_relation_not_observed")
            return
        angle = 0.
        if source.get('axis') is not None:
            angle = float(np.degrees(np.arccos(np.clip(abs(np.dot(source['axis'], axis)), 0., 1.))))
        belief = getattr(self, 'belief', None)
        relative_sigma = float(np.hypot(source.get('sigma_m', .004), destination.get('sigma_m', .004)))
        if (belief is not None and belief.enabled('servo') and allowed is not None
                and state.description['relation'] != 'place_on'
                and lateral + 2 * relative_sigma > allowed and lateral <= allowed):
            raise InteractionPending('relative_clearance_uncertain_reobserve')
        if allowed is not None and allowed > 0 and lateral <= allowed and angle <= 5.:
            state.entry_ready = True
            state.entry_observed = True
            if belief is not None and belief.enabled('relations'):
                from .perception_belief import update_relations
                update_relations(belief, state, self.observer.primitives.env.get_status()['step'],
                                 self.robo.state().arm(arm))
            self.publish('entry_alignment_ready', lateral_error_m=lateral, clearance_m=allowed)
            return True
        if not state.observe_error(lateral):
            hand = self.robo.state().arm(arm)
            self.restage(dict(arm=arm, xyz=hand.tcp_pos, pitch=hand.pitch, yaw=hand.yaw, roll=hand.roll,
                              gripper=self.robo.KEEP, path='line'), 'alignment_not_improving')
        if state.corrections_used >= 3:
            raise InteractionPending("correction_budget_exhausted")
        goal = feature_goal(self.robo.state().arm(arm), source["xyz_m"], destination["xyz_m"],
                            direction=axis, clearance=.025, held_axis=source.get("axis"),
                            max_shift=.15, max_turn_deg=5.)
        if goal is None:
            raise InteractionPending("plan_precontact_transit_first")
        target, angles = goal
        current = np.asarray(self.robo.state().arm(arm).tcp_pos)
        shift = np.asarray(target) - current
        target = current + shift * min(1., .010 / max(1e-9, np.linalg.norm(shift)))
        belief = getattr(self, 'belief', None)
        if belief is not None and belief.enabled('servo'):
            from .perception_belief import bounded_correction
            correction = bounded_correction(current, goal[0], source, destination, axis)
            self.publish('relative_correction_assessment', assessment=correction)
            if correction['status'] != 'correct':
                raise InteractionPending(correction['reason'])
            target = np.asarray(correction['xyz_m'])
        state.consume("correction")
        with self.internal():
            reached = self.scene.run_move(arm, target, angles, self.robo.KEEP)
        state.invalidate("relative_correction")
        self.publish("relative_correction", lateral_error_m=lateral, clearance_m=allowed, reached=bool(reached))
        if not reached:
            raise InteractionPending("relative_correction_blocked")
        self.refresh()

    def after(self, name, params, result, observed):
        state = self.current
        if self.busy or state is None or not getattr(result, "steps_used", 0):
            return
        arm = params["arm"]
        if (name == 'move_to' and params['gripper'] == self.robo.OPEN and state.contact is not None
                and state.contact.get('geometry_source') == 'native' and getattr(result, 'reached', False)
                and not getattr(result, 'blocked', False)):
            hand = self.robo.state().arm(arm)
            if np.linalg.norm(np.subtract(hand.tcp_pos, state.contact['xyz_m'])) <= .025:
                state.contact.update(xyz_m=list(hand.tcp_pos), angles_deg=[hand.pitch, hand.yaw, hand.roll])
        if self.new_close_arm == arm and params['gripper'] == self.robo.CLOSE:
            hand = self.robo.state().arm(arm)
            holding = bool(result.holding) if name == 'set_gripper' else tools.HOLD_MIN_OPENING < hand.gripper < .9
            state.holder = arm if holding else None
            state.identity = 'unknown'
            state.stability = 'unknown'
            state.local_feature = None
            state.last_hand = None
            closed = self.recovery.perception.closed.get(arm)
            if closed:
                self.close_observation = closed[0]
        belief = getattr(self, 'belief', None)
        if self.new_close_arm == arm and params['gripper'] == self.robo.CLOSE and belief is not None:
            belief.instances.setdefault(state.reference, {}).pop('identity', None)
        if belief is not None and belief.enabled('geometry'):
            memory = belief.instances.setdefault(state.reference, {})
            object_tracker = memory.get('object_tracker')
            if object_tracker is not None:
                current_obs = tools._obs(self.observer.primitives)
                shown = tools._shown(current_obs)
                frames = {}
                for camera in object_tracker.frames:
                    view = tools._view(camera, shown)
                    color = (tools._camera(current_obs, camera) or {}).get('color')
                    if view is not None and color is not None:
                        frames[camera] = view, color
                object_motion = object_tracker.observe(frames)
                memory['object_observation'] = (self.observer.primitives.env.get_status()['step'], object_motion)
                self.publish('object_motion_observed', evidence=object_motion)
            tracker = memory.get('support_tracker')
            if tracker is not None:
                current_obs = tools._obs(self.observer.primitives)
                shown = tools._shown(current_obs)
                frames = {}
                for camera in tracker.frames:
                    view = tools._view(camera, shown)
                    color = (tools._camera(current_obs, camera) or {}).get('color')
                    if view is not None and color is not None:
                        frames[camera] = view, color
                support = tracker.observe(frames)
                step = self.observer.primitives.env.get_status()['step']
                memory['support_observation'] = (step, support)
                if support['status'] == 'moving' and observed and observed.get('status') == 'confirmed':
                    observed = {**observed, 'status': 'co_moving', 'support_co_motion': True}
                self.publish('support_motion_observed', evidence=support)
            if observed is not None:
                decision = belief.identity(state, self.observer.primitives.env.get_status()['step'], observed)
                observed = {**observed, 'status': decision['status'], 'identity_belief': decision}
        if observed is not None:
            state.identity = observed["status"]
            if state.identity == "confirmed":
                state.holder = arm
        if params["gripper"] == self.robo.OPEN and state.holder == arm:
            state.released_step = self.observer.primitives.env.get_status()['step']
            state.result_status = 'release_unverified'
            state.release_observations.clear()
            state.holder = None
            self.last_release = state.reference
        state.invalidate("physical_action")
        if belief is not None and belief.enabled('servo'):
            from .perception_belief import advance_features
            advance_features(belief, state, self.observer.primitives.env.get_status()['step'],
                             self.robo.state().arm(arm))
        if state.holder == arm and name == 'move_to':
            hand = self.robo.state().arm(arm)
            if state.last_hand is not None and kin.rotation_error(
                    kin.rot_from_quat(hand.eef_quat), kin.rot_from_quat(state.last_hand.eef_quat)) > 5.:
                self.refresh()
            state.last_hand = hand
        threshold = state.description.get('terminal_regrasp_lift_m')
        relation_mode = belief is not None and belief.enabled('relations')
        if (not relation_mode and state.regrasp_origin is not None and observed is not None
                and observed.get('status') == 'confirmed' and state.holder == arm
                and isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
                and .01 <= threshold <= .30):
            hand = self.robo.state().arm(arm)
            if hand.tcp_pos[2] - state.regrasp_origin[2] >= threshold + .005:
                state.terminal_reached = True
                state.result_status = 'local_goal_confirmed'
                self.publish('local_goal_confirmed_stop_physical_actions_and_finish_success')
        self.publish("physical_action_observed")
        if state.released_step is not None and state.holder is None:
            self.verify_release(arm)
        if relation_mode:
            from .perception_belief import update_relations
            released = self.scene.released.get(arm)
            progress = update_relations(
                belief, state, self.observer.primitives.env.get_status()['step'],
                self.robo.state().arm(arm), released[1] if released else None, observed,
                closed=self.new_close_arm == arm and params['gripper'] == self.robo.CLOSE)
            self.publish('relation_progress', progress=progress)
            if progress['complete'] and not progress['acknowledged']:
                raise InteractionPending('local_relation_confirmed_review_progress_before_next_action')
        if getattr(self, 'short_lift_pending', None) == arm:
            self.short_lift_pending = None
            raise InteractionPending('short_lift_executed_review_identity_before_transport')
        if state.terminal_reached:
            self.kit._finish({'status': 'success', 'summary':
                              'Confirmed the same released target was regrasped and lifted to the requested terminal height.'})
            raise InteractionPending('local_goal_confirmed_stop_physical_actions_and_finish_success')

    def verify_release(self, arm):
        state = self.current
        if state.result_status == 'relation_confirmed' or self.model_calls >= 16:
            return
        if arm not in self.scene.released:
            return
        target, release_hand, _ = self.scene.released[arm]
        hand = self.robo.state().arm(arm)
        if hand.gripper < .90 or np.linalg.norm(np.subtract(hand.tcp_pos, release_hand.tcp_pos)) < .06:
            return
        state.target = target
        measured = self.refresh()
        source, dest = (measured.get(k, {}) for k in ('source', 'destination'))
        if source.get('status') != 'ok' or dest.get('status') != 'ok':
            state.result_status = 'release_unverified'
            return
        delta = np.subtract(source['xyz_m'], dest['xyz_m'])
        axis = state.approach_axis
        if axis is None:
            axis = np.asarray([0., 0., 1.]) if state.description['relation'] == 'place_on' else None
        if axis is None:
            return
        axial = float(np.dot(delta, axis))
        lateral = float(np.linalg.norm(delta - axial * axis))
        allowed = .008 if state.description['relation'] == 'place_on' else contact_margin(source, dest)
        relation = (abs(axial) <= .010 if state.description['relation'] == 'place_on' else
                    state.entry_observed and -.06 <= axial <= 0.)
        stable_relation = relation and allowed is not None and allowed > 0 and lateral <= allowed
        if not stable_relation:
            state.result_status = 'relation_not_observed'
            return
        current = (measured['step'], np.asarray(source['xyz_m']), delta)
        if not state.release_observations or current[0] > state.release_observations[-1][0]:
            state.release_observations.append(current)
        previous = next((r for r in reversed(state.release_observations[:-1]) if current[0] - r[0] >= 3), None)
        if previous is not None:
            tolerance = max(.004, float(np.hypot(source.get('sigma_m', .004), dest.get('sigma_m', .004))))
            stable = max(np.linalg.norm(current[1] - previous[1]),
                         np.linalg.norm(current[2] - previous[2])) <= tolerance
            state.result_status = 'relation_confirmed' if stable else 'release_moving'
        self.publish('released_relation_observed', lateral_error_m=lateral, axial_error_m=axial,
                     distinct_observations=len(state.release_observations))

    def ensure_identity_reference(self, arm):
        """Acquire a usable wrist reference before the fingers hide the target.

        The existing lift verifier needs a selected preclose silhouette. Moving
        only after lifting cannot recover that missing observation retroactively.
        """
        other = 'left' if arm == 'right' else 'right'
        def visible():
            obs = tools._obs(self.observer.primitives)
            for camera in (f'cam_{arm}_wrist', f'cam_{other}_wrist'):
                surface, evidence = sam3_grasp.frozen_surface(self.observer.primitives,
                                                             self.current.target, obs, camera)
                if surface is not None:
                    self.bound_staging = obs
                    self.publish('preclose_identity_reference', camera=camera, evidence=evidence)
                    return True
            return False
        if visible():
            return
        self.publish('preclose_identity_view_required')
        if self.reobserve(arm, observer_arm=other) and visible():
            return
        # Missing auxiliary wrist evidence does not invalidate the original
        # selected-instance localization or precision contact execution. Keep
        # that grasp available; subsequent identity checks remain mandatory.
        self.publish('preclose_reference_unresolved_native_grasp_preserved')

    def observe_native_frame(self, observation):
        """Consume existing execution RGB continuously; no extra action or model call."""
        belief = getattr(self, 'belief', None)
        state = self.current
        if belief is None or not belief.enabled('geometry') or state is None:
            return
        memory = belief.instances.get(state.reference, {})
        shown = tools._shown(observation)
        for role in ('object', 'support'):
            tracker = memory.get(role + '_tracker')
            if tracker is None:
                continue
            frames = {}
            for camera in tracker.frames:
                view = tools._view(camera, shown)
                color = (tools._camera(observation, camera) or {}).get('color')
                if view is not None and color is not None:
                    frames[camera] = view, color
            try:
                memory[role + '_continuous'] = tracker.observe(frames)
            except (ValueError, RuntimeError, cv2.error) as exc:
                memory[role + '_continuous'] = {'status': 'unknown', 'reason': str(exc)}

    def acknowledge_interaction(self, next_instruction=None):
        belief = getattr(self, 'belief', None)
        if belief is None or not belief.enabled('relations') or self.current is None:
            raise ValueError('No active relation monitor')
        from .perception_belief import relation_monitor
        monitor = relation_monitor(belief, self.current)
        if not monitor.complete:
            raise InteractionPending('local_relation_not_confirmed')
        if next_instruction is not None and (not isinstance(next_instruction, str)
                or not next_instruction.strip() or len(next_instruction) > 1000):
            raise ValueError('Provide one nonempty remaining local instruction')
        monitor.acknowledged = True
        self.publish('local_progress_acknowledged')
        receipt = monitor.receipt()
        if next_instruction is not None:
            # The original whole-task instruction remains owned by PoS.
            self.instruction = next_instruction.strip()
            self.current = None
            self.last_prepare_step = -1
            self.last_prepare_error = None
            self.measurement_cache.clear()
            self.new_close_arm = None
            self.short_lift_pending = None
        return receipt

    def closing_context(self, name, arm, grip, fallback):
        self.new_close_arm = None
        state = self.current
        if (self.busy or state is None or grip != self.robo.CLOSE
                or (name == "move_to" and self.recovery.perception.commands.get(arm) == grip)):
            return fallback
        hand = self.robo.state().arm(arm)
        if state.contact is None or np.linalg.norm(np.subtract(hand.tcp_pos, state.contact["xyz_m"])) > .012:
            raise InteractionPending("selected_contact_not_reached")
        self.ensure_identity_reference(arm)
        self.new_close_arm = arm
        self.close_observation = CloseObservation(
            hand, self.observer.primitives.env.get_status()["step"], state.target,
            self.bound_staging, tools._obs(self.observer.primitives))
        return self.close_observation

    def take_reports(self):
        rows, self.reports = self.reports, []
        if not rows:
            return []
        # Full observations already live in the event log. Repeating every pixel and
        # intermediate receipt in the planner context made blocked episodes grow rapidly.
        decisions = [r for r in rows[:-1] if r.get('reason') not in
                     ('physical_action_observed', 'features_observed')][-3:]
        keys = ('interaction', 'reason', 'identity', 'stability', 'holder', 'measured_step',
                'views_used', 'corrections_used', 'restages_used', 'contact', 'target',
                'result_status', 'continuation_assessment', 'model_calls', 'vision_seconds', 'detail',
                'reference_geometry')
        result = [{k: row[k] for k in keys if k in row} for row in (*decisions, rows[-1])]
        features = rows[-1].get('features', {})
        result[-1]['features'] = {name: {k: value[k] for k in
            ('status', 'reason', 'kind', 'xyz_m', 'axis', 'radius_m', 'sigma_m') if k in value}
            for name in ('source', 'destination', 'grasp') if isinstance(value := features.get(name), dict)}
        result[-1]['description'] = rows[-1].get('description')
        return result
