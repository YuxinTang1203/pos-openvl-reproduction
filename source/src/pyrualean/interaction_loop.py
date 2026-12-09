"""Task-independent local interaction planning in the existing PoS execution loop."""
from contextlib import contextmanager
from dataclasses import replace
from time import monotonic
import json

import cv2
import numpy as np
from .perception_quality import record_observation

from . import sam3_grasp
from .contact_features import observer_pose, candidate_mating_poses
from .feature_alignment import feature_goal
from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools
from .interaction_observation import FeatureObserver, ask_frames, describe, pixel, choose_instance, contact_intent
from .interaction_state import InteractionState, contact_margin
from .interaction_perception import CloseObservation


def actionable(feature):
    """A partial visible anchor cannot authorize a full contact relation."""
    return feature.get('status') == 'ok' and feature.get('actionable', True)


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


def candidate_view_score(view, points, fixed, observer, evaluate, *, approximate_occlusion=False):
    rows, cols, depth = view.project(np.asarray(points))
    if np.min(depth) < .06 or np.min(np.r_[rows, cols, view.shape[0]-rows, view.shape[1]-cols]) < 30:
        return None
    hidden = sight.robot_pixels(view, fixed, own=observer, scale=1., between=False)
    occluded = any(hidden[int(round(r)), int(round(c))] for r, c in zip(rows, cols))
    if occluded and not approximate_occlusion:
        return None
    value = evaluate(view)
    # The robot silhouette is deliberately generous and has no target depth.
    # For relation inspection, overlap lowers preference instead of vetoing
    # every view of an object held between fingers. Motion planning is unchanged.
    return value * (.25 if occluded else 1.) if value is not None else None


class InteractionLoop:
    def __init__(self, recovery, precision, instruction, *, selection_scope='specific', active_perception=None,
                 grasp_approach_arms=(), prepared_candidate_handoff=False):
        self.recovery, self.precision = recovery, precision
        self.robo, self.kit = recovery.robo, recovery.kit
        self.scene = recovery.scene
        self.instruction = instruction
        self.selection_scope = selection_scope
        self.prepared_candidate_handoff = prepared_candidate_handoff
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
        self.last_release = None
        self.bound_staging = None
        self.close_observation = None
        self.new_close_arm = None
        self.short_lift_pending = None
        self.active_perception = None
        if active_perception is not None:
            from .active_perception import ActivePerception
            from .object_state import ObjectState
            registry = getattr(self.observer.primitives, 'instance_geometry', None)
            if registry is None:
                registry = self.observer.primitives.instance_geometry = ObjectState()
            self.active_perception = ActivePerception(active_perception, registry)
            recovery.phases.interaction_loop = self

        self.robo.prepare_interaction = self.kit._globals["prepare_interaction"] = self.prepare
        self.robo.observe_interaction = self.kit._globals["observe_interaction"] = self.observe_review
        self.grasp_approach_arms = tuple(grasp_approach_arms)
        if self.grasp_approach_arms:
            self.robo.select_grasp_arm = self.kit._globals['select_grasp_arm'] = self.select_grasp_arm

    def select_grasp_arm(self, xyz, *, preferred, pitch, yaw, roll=0.0, path='auto'):
        """Preview both allowed arms before the bound target's first approach."""
        current = self.current
        if (current is None or current.holder is not None or current.released_step is not None
                or current.contact is not None or current.terminal_reached):
            return {'status': 'no_bound_pregrasp', 'arm': None}
        goal = np.asarray(xyz, dtype=float)
        if goal.shape != (3,) or not np.isfinite(goal).all():
            raise ValueError('grasp approach position must contain three finite numbers')
        step = self.observer.primitives.env.get_status()['step']
        if current.binding.get('source_step') != step:
            return {'status': 'stale_grasp_binding', 'arm': None}
        target = current.target
        clearance = goal[2] - target.top_z
        if np.linalg.norm(np.subtract(goal[:2], target.center[:2])) > .085 or not .015 <= clearance <= .20:
            return {'status': 'not_a_bound_approach', 'arm': None}
        state = self.robo.state()
        if state.truncated:
            return {'status': 'motion_budget_exhausted', 'arm': None}
        report = tools.preview_grasp_arm(state, self.robo.state(0), goal, preferred=preferred,
                                         allowed_arms=self.grasp_approach_arms, pitch=pitch, yaw=yaw,
                                         roll=roll, path=path)
        status = 'arm_selected' if report['arm'] is not None else 'kinematic_path_unavailable'
        self.recovery.phases.event('grasp_arm_preflight', status=status, native_step=step,
                                   preferred=preferred, **report)
        return {'status': status, **report}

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
        if self.current is not None:
            self.current.reason = reason
        report = {**(self.current.receipt() if self.current else {}), "reason": reason,
                  "model_calls": self.model_calls, "vision_seconds": self.vision_seconds, **extra}
        memory = getattr(self, 'active_perception', None)
        if memory is not None and self.current is not None:
            step = self.observer.primitives.env.get_status()['step']
            hand = self.robo.state().arm(self.current.holder) if self.current.holder else None
            report['perception_memory'] = memory.receipt(self.current, step, hand)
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
                intent = contact_intent(instruction, self.ask)
                self.intent = intent
                description = describe({'cam_head': head}, semantic_instruction, self.ask, intent=intent,
                                       generic=getattr(self, 'active_perception', None) is not None)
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
                if self.active_perception is not None:
                    self.current.use_objects(self.active_perception.objects)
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

    def refresh(self, *, semantic=True):
        state = self.current
        step = self.observer.primitives.env.get_status()['step']
        # The same native step can contain different selected instances/features.
        import json
        key = (state.reference, step, json.dumps(state.binding, sort_keys=True),
               json.dumps(state.description, sort_keys=True))
        if (state.measurements.get('step') == step and getattr(self, '_measurement_key', None) == key
                and (not semantic or getattr(self, '_measurement_semantic', False))):
            return state.measurements
        try:
            measured = (self.observer.measure(state) if semantic else
                        self.observer.measure(state, semantic=False))
        except (OSError, RuntimeError, ValueError) as exc:
            if getattr(self, 'active_perception', None) is None:
                raise
            measured = dict(status='unknown', step=step, reason='observer_unavailable', detail=str(exc))
        state.measurements = measured
        self._measurement_key = key
        self._measurement_semantic = semantic
        state.measured_step = step if measured.get("status") == "observed" else -1
        feature = measured.get("source", {})
        if getattr(self, 'active_perception', None) is None and state.holder and actionable(feature) and feature.get("semantic_status") != "proposal":
            hand = self.robo.state().arm(state.holder)
            local = kin.rot_from_quat(hand.eef_quat).T @ (np.asarray(feature["xyz_m"]) - hand.tcp_pos)
            if state.local_feature is not None:
                drift = float(np.linalg.norm(local - state.local_feature))
                threshold = max(.004, 2 * feature.get("sigma_m", .003))
                state.stability = "slipping" if drift > threshold else "stable"
                measured["relative_drift_m"] = drift
            state.local_feature = local
        memory = getattr(self, 'active_perception', None)
        if memory is not None:
            hand = self.robo.state().arm(state.holder) if state.holder else None
            memory.update(state, measured, step, hand)
        self.publish("features_observed")
        return measured

    def observe_missing(self, arm, measured=None):
        """One question, one look, then return the evidence available to the action."""
        measured = self.refresh() if measured is None else measured
        memory = getattr(self, 'active_perception', None)
        state = self.current
        roles = ['source'] + (['destination'] if state.reference_target is not None else [])
        if memory is None or all(actionable(measured.get(role, {})) for role in roles):
            return measured
        question = memory.question(state, measured)
        if memory.attempted(question):
            return measured
        before_identity = state.identity
        self.publish('missing_information_observation', observation_question=question)
        self.reobserve(arm)
        # Even an unavailable arm or exhausted motion budget consumes this
        # question's attempt, so an unchanged failure cannot become a retry loop.
        if not memory.attempted(question):
            memory.note_view(state, None, measured, state.measurements, question, [], before_identity)
        measured = state.measurements or measured
        if any(not actionable(measured.get(role, {})) for role in roles):
            self.publish('observation_unresolved_native_action_preserved', observation_question=question)
        return measured

    @record_observation('completion_observe')
    def observe_review(self, question):
        """Acquire a reachable view of the bound relation for the pending audit."""
        state = self.current
        if state is None or state.target is None:
            return self.publish('completion_observation_unavailable', question=question,
                                observation_reason='no_bound_target')
        arm = state.holder or 'left'
        step = self.observer.primitives.env.get_status()['step']
        moved = self.reobserve(arm, review_question=question)
        reason = state.reason
        # Show original camera artifacts AFTER the motion, through the normal
        # toolkit/OpenVL delivery path. A crop/annotation is not a new capture.
        for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            self.robo.show(camera)
        return self.publish('completion_observation', question=question, moved=bool(moved),
                            observation_reason=reason, before_native_step=step,
                            after_native_step=self.observer.primitives.env.get_status()['step'])

    @record_observation('interaction_reobserve')
    def reobserve(self, arm, *, observer_arm=None, review_question=None):
        """Choose a calibrated side/low/overhead view of the relevant feature pair."""
        state = self.current
        if state.views_used >= 3 or self.scene.spare() < 35:
            self.publish('observation_budget_unavailable')
            return False
        robot = self.robo.state()
        observer = observer_arm or (arm if state.holder is None and robot.arm(arm).gripper >= .90 else
                                    "left" if arm == "right" else "right")
        fixed_arm = 'left' if observer == 'right' else 'right'
        stationary, initial = robot.arm(fixed_arm), robot.arm(observer)
        if initial.gripper < .90:
            self.publish('observer_arm_occupied')
            return False
        measured = state.measurements
        memory = getattr(self, 'active_perception', None)
        decision_views = memory is not None and memory.options.get('view_selection', True)
        features, hypotheses = [], []
        question = None
        before_measurement = measured
        identity_before = state.identity
        if decision_views:
            step = self.observer.primitives.env.get_status()['step']
            hand = robot.arm(state.holder) if state.holder else None
            features = memory.planning_points(state, measured, step, hand)
            question = memory.question(state, measured)
            if review_question:
                request = memory.request(state, measured)
                question = json.dumps({**request, 'kind':'outcome_relation',
                                       'review_question':review_question}, sort_keys=True)
            if memory.attempted(question):
                self.publish('observation_already_attempted', observation_question=question)
                return False
            if state.holder and state.identity != 'confirmed' and state.target is not None:
                hypotheses = [np.asarray(state.target.center), np.asarray(robot.arm(state.holder).tcp_pos)]
                if np.linalg.norm(hypotheses[0]-hypotheses[1]) < .01:
                    hypotheses = []
        if review_question:
            # The auditor asks about the relation, even when the local tracker
            # already confirmed identity. Keep both held and original positions
            # in view instead of planning around an unrelated missing part.
            features = [np.asarray(robot.arm(state.holder).tcp_pos if state.holder else state.target.center)]
            hypotheses = [np.asarray(state.target.center)] if state.holder else []
            if state.reference_target is not None:
                hypotheses.append(np.asarray(state.reference_target.center))
        points = [np.asarray(m["xyz_m"]) for name in ("source", "destination")
                  if (m := measured.get(name, {})).get("status") == "ok"]
        if (decision_views or review_question) and features:
            points = features + hypotheses
        if not points:
            points = [np.asarray(stationary.tcp_pos if state.holder else state.target.center)]
        if not decision_views and measured.get('destination', {}).get('status') != 'ok' and state.reference_target is not None:
            points.append(np.asarray(state.reference_target.center))
        seed = np.mean(points, axis=0)
        fixed = tools._shown(tools._obs(self.observer.primitives))
        candidates = []
        initial_view = sight.wrist_view([*initial.eef_pos, *initial.eef_quat]) if decision_views else None
        def evaluate_view(view):
            if decision_views:
                return memory.view_score(state, view, features, initial_view.pos, question, hypotheses)
            return observation_score(view, points, measured, initial.tcp_pos)
        # Reuse the precision executor's reachable overhead/oblique observer
        # search as well as the feature-centric proposals. A feature view need
        # not force the wrist into a low pose on the far side of its workspace.
        from .precision_execution import select_wrist_pose
        def score_native_view(view):
            return candidate_view_score(view, points, fixed, observer, evaluate_view,
                                        approximate_occlusion=bool(review_question))
        native = select_wrist_pose(observer, initial, fixed_arm, stationary, seed,
                                   score_view=score_native_view, step_budget=self.scene.spare()-10,
                                   near_views=True)
        if native is not None:
            xyz, pitch, yaw = native
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = kin.orientation(pitch, yaw, 0.), xyz
            key = ('precision', *np.rint(np.asarray(xyz)/.025).astype(int), round(pitch), round(yaw))
            if decision_views:
                key = (question, key)
            if key not in state.rejected_views:
                if decision_views:
                    flange = pose.copy()
                    flange[:3, 3] -= kin.TCP_OFFSET * flange[:3, 0]
                    view = sight.wrist_view([*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])])
                    value = score_native_view(view)
                    if value is not None and value > 0:
                        candidates.append((-value, key, pose))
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
                if decision_views:
                    key = (question, key)
                if key in state.rejected_views:
                    continue
                flange = pose.copy()
                flange[:3, 3] -= kin.TCP_OFFSET * flange[:3, 0]
                view = sight.wrist_view([*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])])
                score = score_native_view(view)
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
                    if not review_question:
                        self.refresh()
                    elif memory is not None:
                        # A review-triggered view is also a new calibrated
                        # observation of the same instance. Measure visible
                        # material without another semantic/API request.
                        self.refresh(semantic=False)
                    if state.holder:
                        self.confirm_identity(arm)
                    restored = True  # All subsequent paths are planned from the new observer pose.
                else:
                    restored = self.scene.move_pose(observer, home, self.robo.OPEN)
            self.publish("active_view", moved=bool(moved), observer_ready=bool(restored),
                         returned_home=bool(not moved and restored), observer=observer)
            if not restored:
                raise InteractionPending("observation_pose_not_restored")
            # Features are current only if the holder stayed still; next measurement uses a fresh snapshot.
            if np.linalg.norm(np.subtract(self.robo.state().arm(fixed_arm).tcp_pos, stationary.tcp_pos)) > .002:
                state.invalidate("holding_arm_changed_during_view")
                return False
            if decision_views:
                actual = self.robo.state().arm(observer)
                actual_view = sight.wrist_view([*actual.eef_pos, *actual.eef_quat])
                assessment = memory.note_view(state, actual_view, before_measurement, state.measurements,
                                              question, features, identity_before)
                self.publish('active_view_information', **assessment)
            return bool(moved)
        if decision_views:
            memory.note_view(state, initial_view, before_measurement, before_measurement,
                             question, features, identity_before)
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
        if reading['status'] == 'confirmed':
            state.identity = 'confirmed'
            self.recovery.perception.carried[arm] = start
        elif reading['status'] == 'stationary':
            state.identity = 'stationary'
        self.record_relation('grasp', state.identity, dict(
            step=self.observer.primitives.env.get_status()['step'],
            evidence_id='identity-view:' + str(self.observer.primitives.env.get_status()['step'])),
            holder=state.holder, source='visual_motion_verifier')
        self.publish('identity_reobserved', evidence=reading)

    def restage(self, params, reason):
        state = self.current
        if state.identity != 'confirmed' or not state.consume('restage'):
            raise InteractionPending('restage_identity_or_budget_unavailable')
        self.publish('restage_requested', trigger=reason)
        source = self.refresh().get('source', {})
        start = self.recovery.perception.carried.get(params['arm'])
        if start is None or (state.description.get('keep_free') and not actionable(source)):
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
            needs_parts = (state.target.views < 2 or state.description.get("keep_free")
                           and state.description.get("relation") in ("align", "pass_through"))
            generic = getattr(self, 'active_perception', None) is not None
            readings = (self.refresh() if needs_parts else
                        self.refresh(semantic=False) if generic else state.measurements)
            if readings and generic and needs_parts:
                readings = self.observe_missing(arm, readings)
        except (OSError, RuntimeError, ValueError) as exc:
            readings = {}
            self.publish('auxiliary_features_unavailable_native_grasp_preserved', detail=str(exc))
        grasp = readings.get("grasp", {})
        source, destination = (readings.get(name, {}) for name in ("source", "destination"))
        # Missing future contact geometry does not invalidate a reliable current grasp.
        if state.target.views < 2 and getattr(self, 'active_perception', None) is None:
            if self.reobserve(arm):
                readings = state.measurements
                grasp, source, destination = (readings.get(name, {}) for name in ("grasp", "source", "destination"))
        robot = self.robo.state()
        hand = robot.arm(arm)
        options, staging_options, reasons = [], [], []
        relation_known = (actionable(source) and actionable(destination)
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
            if actionable(source) and actionable(destination):
                virtual = type('Hand', (), {'tcp_pos': pose[:3, 3], 'eef_quat': kin.quat_wxyz(pose[:3, :3])})()
                if source.get('axis') is not None and destination.get('axis') is not None:
                    goals = candidate_mating_poses(virtual, source['xyz_m'], source['axis'],
                                                   destination['xyz_m'], destination['axis'], [.04])
                    if goals:
                        staging_options.append(((basic[1],), pose, width, goals[0][0]))
            free_distance = .1
            if (actionable(source) and source.get('kind') in ('axis', 'opening')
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
        if getattr(self, 'active_perception', None) is not None:
            self.current.use_objects(self.active_perception.objects)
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
        if state.terminal_reached:
            raise InteractionPending("local_goal_confirmed_stop_physical_actions_and_finish_success")
        arm = params["arm"]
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
                state.contact = {'xyz_m': result['regrasp_xyz_m'],
                                 'angles_deg': result['regrasp_angles_deg'],
                                 'source_step': self.observer.primitives.env.get_status()['step']}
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
                    if getattr(self, 'active_perception', None) is None or state.identity == 'stationary':
                        raise InteractionPending('confirm_selected_object_before_transport')
                    self.publish('identity_unresolved_review_after_motion')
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
            if (local and near is None and state.description['relation'] in ('align', 'pass_through')
                    and getattr(self, 'active_perception', None) is not None):
                measured = self.observe_missing(arm)
                near = measured.get('destination', {}).get('xyz_m')
            measured_relation = all(actionable(state.measurements.get(k, {}))
                                    for k in ('source', 'destination'))
            needs_servo = state.description['relation'] != 'place_on' or measured_relation
            if near is not None and np.linalg.norm(xyz - near) < .18 and local and needs_servo:
                aligned = self.align(arm)
                if aligned:
                    # Limit a permitted entry to the measured axis, preserving lateral alignment.
                    readings = state.measurements
                    axis = np.asarray(readings['destination'].get('axis') or [0., 0., 1.])
                    axis /= np.linalg.norm(axis)
                    hand = self.robo.state().arm(arm)
                    advance = float(np.clip(np.dot(xyz - hand.tcp_pos, axis), -.010, .010))
                    params['xyz'] = (np.asarray(hand.tcp_pos) + advance * axis).tolist()
                    params.update(pitch=hand.pitch, yaw=hand.yaw, roll=hand.roll)
                    return True
                if aligned is None and getattr(self, 'active_perception', None) is not None:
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
                if getattr(self, 'active_perception', None) is not None and state.identity != 'stationary':
                    self.publish('identity_unresolved_native_action_preserved')
                    return None
                raise InteractionPending("held_instance_unconfirmed")
        if state.description["relation"] in ('lift', 'unknown'):
            if state.description['relation'] == 'unknown':
                self.publish('auxiliary_relation_unknown_native_execution_preserved')
            return
        measured = self.observe_missing(arm) if getattr(self, 'active_perception', None) is not None else self.refresh()
        source, destination = (measured.get(name, {}) for name in ("source", "destination"))
        if release and any(not actionable(item) for item in (source, destination)):
            if self.native_support_ready(arm, measured):
                self.publish('native_support_relation_prechecked', result_status='release_requires_verification')
                return
        if (any(not actionable(item) for item in (source, destination))
                and getattr(self, 'active_perception', None) is None):
            if self.reobserve(arm):
                source, destination = (state.measurements.get(name, {}) for name in ("source", "destination"))
        if any(not actionable(item) for item in (source, destination)):
            if getattr(self, 'active_perception', None) is not None:
                self.publish('contact_features_unresolved_native_action_preserved')
                return None
            raise InteractionPending("contact_features_unresolved")
        if state.stability == "slipping":
            raise InteractionPending("restore_support_and_regrasp")
        axis = destination.get("axis")
        if axis is None and state.description["relation"] == "place_on":
            axis = [0., 0., 1.]
        if axis is None or (state.description["relation"] != "place_on" and source.get("axis") is None):
            if getattr(self, 'active_perception', None) is not None:
                self.publish('contact_axis_unresolved_native_action_preserved')
                return None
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
        if allowed is not None and allowed > 0 and lateral <= allowed and angle <= 5.:
            state.entry_ready = True
            state.entry_observed = True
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
        state.consume("correction")
        with self.internal():
            reached = self.scene.run_move(arm, target, angles, self.robo.KEEP)
        state.invalidate("relative_correction")
        self.publish("relative_correction", lateral_error_m=lateral, clearance_m=allowed, reached=bool(reached))
        if not reached:
            raise InteractionPending("relative_correction_blocked")
        self.refresh()

    def after(self, name, params, result, observed, *, previous_holder=None):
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
        if observed is not None:
            state.identity = observed["status"]
            if state.identity == "confirmed":
                state.holder = arm
        if params["gripper"] == self.robo.OPEN and arm in (previous_holder, state.holder):
            state.released_step = self.observer.primitives.env.get_status()['step']
            state.result_status = 'release_unverified'
            state.release_observations.clear()
            state.holder = None
            self.last_release = state.reference
        state.invalidate("physical_action")
        memory = getattr(self, 'active_perception', None)
        unheld_approach = (name == 'move_to' and params['gripper'] == self.robo.OPEN
                          and state.target is not None and state.holder is None and previous_holder is None
                          and state.released_step is None and observed is None)
        if memory is not None:
            memory.after_action(state, observed, self.observer.primitives.env.get_status()['step'],
                                object_may_have_moved=not unheld_approach)
        if memory is not None and unheld_approach:
            # Ordinary approach motion already produced a new calibrated view.
            # Consume it before closing; otherwise the next measurement may be
            # after contact, when the old static reference is no longer valid.
            self.refresh(semantic=False)
        if state.holder == arm and name == 'move_to':
            hand = self.robo.state().arm(arm)
            if state.last_hand is not None and kin.rotation_error(
                    kin.rot_from_quat(hand.eef_quat), kin.rot_from_quat(state.last_hand.eef_quat)) > 5.:
                self.refresh()
            state.last_hand = hand
        threshold = state.description.get('terminal_regrasp_lift_m')
        if (state.regrasp_origin is not None and observed is not None
                and observed.get('status') == 'confirmed' and state.holder == arm
                and isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
                and .01 <= threshold <= .30):
            hand = self.robo.state().arm(arm)
            if hand.tcp_pos[2] - state.regrasp_origin[2] >= threshold + .005:
                state.terminal_reached = True
                state.result_status = 'local_goal_confirmed'
                self.publish('local_goal_confirmed_stop_physical_actions_and_finish_success')
        self.publish("physical_action_observed")
        if (state.description.get('terminal_after_relation') is True
                and state.description.get('relation') == 'lift'
                and observed is not None and observed.get('status') == 'confirmed'):
            state.terminal_reached = True
            state.result_status = 'completion_candidate'
            self.publish('completion_candidate_preserve_scene_for_review')
        # A short identity-check lift can itself satisfy the terminal goal.
        # Complete that transition before asking the planner to review transport.
        if state.terminal_reached:
            self.short_lift_pending = None
            # End this code cell, then register its evidence before PoS reviews it.
            # A local relation never bypasses the whole-task finish reviewer.
            raise InteractionPending('local_goal_ready_for_completion_review')
        if getattr(self, 'short_lift_pending', None) == arm:
            self.short_lift_pending = None
            raise InteractionPending('short_lift_executed_review_identity_before_transport')
        if state.released_step is not None and state.holder is None:
            self.verify_release(arm)
            if state.description.get('terminal_after_relation') is True and state.result_status == 'relation_confirmed':
                state.terminal_reached = True
                self.publish('completion_candidate_preserve_scene_for_review')
                raise InteractionPending('local_goal_ready_for_completion_review')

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
        measured = self.observe_missing(arm) if getattr(self, 'active_perception', None) is not None else self.refresh()
        source, dest = (measured.get(k, {}) for k in ('source', 'destination'))
        if not actionable(source) or not actionable(dest):
            state.result_status = 'release_unverified'
            self.record_relation('support' if state.description['relation'] == 'place_on' else 'insertion',
                                 'unknown', measured, reason='contact_relation_not_measured')
            self.publish('released_relation_unknown', observation_question=(
                self.active_perception.question(state, measured) if self.active_perception else None))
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
        if getattr(self, 'active_perception', None) is not None:
            state.result_status = 'relation_observed'
            self.record_relation('support' if state.description['relation'] == 'place_on' else 'insertion',
                                 'relation_observed', measured, stability='not_tested')
            self.publish('released_relation_observed', lateral_error_m=lateral, axial_error_m=axial)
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
        self.record_relation('support' if state.description['relation'] == 'place_on' else 'insertion',
                             state.result_status, measured, lateral_error_m=lateral, axial_error_m=axial)
        self.publish('released_relation_observed', lateral_error_m=lateral, axial_error_m=axial,
                     distinct_observations=len(state.release_observations))

    def record_relation(self, kind, status, measured, **details):
        memory = getattr(self, 'active_perception', None)
        if memory is None:
            return
        from .object_state import object_id
        state = self.current
        memory.objects.relation(object_id(state, 'source'), object_id(state, 'destination'),
            kind, status, measured.get('step', state.measured_step), measured.get('evidence_id'), **details)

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
                'reference_geometry', 'observation_question')
        result = [{k: row[k] for k in keys if k in row} for row in (*decisions, rows[-1])]
        binding = rows[-1].get('binding')
        if (rows[-1].get('reason') == 'prepared' and binding and self.prepared_candidate_handoff
                and self.current is not None and binding == self.current.binding):
            adapter = self.kit.evidence_adapter
            record = adapter.groundings.get(binding.get('binding_id'))
            if record is not None and adapter.frame_context(record['source_image_id'])['current_camera_pixels']:
                result[-1]['prepared_candidate'] = {
                    key: binding[key] for key in ('binding_id', 'candidate_number', 'camera', 'source_step')
                }
        features = rows[-1].get('features', {})
        result[-1]['features'] = {name: {k: value[k] for k in
            ('status', 'reason', 'kind', 'geometry_kind', 'xyz_m', 'axis', 'radius_m', 'sigma_m', 'actionable') if k in value}
            for name in ('source', 'destination', 'grasp') if isinstance(value := features.get(name), dict)}
        result[-1]['description'] = rows[-1].get('description')
        memory = rows[-1].get('perception_memory')
        if memory is not None:
            result[-1]['perception_memory'] = {
                'objects': [{**{k: obj[k] for k in ('instance_id', 'identity', 'holder', 'prediction', 'verification')},
                             'features': [{k: f[k] for k in ('feature_id', 'geometry_kind', 'status', 'xyz_m',
                                 'observed_step', 'temporal_status', 'last_reliable') if k in f}
                                 for f in obj['features'][-4:]]} for obj in memory['objects']],
                'next_observation': memory['next_observation'],
                'recent_view_results': [{k: row[k] for k in ('question', 'observed_gain', 'useful')}
                                        for row in memory['observation_attempts'][-2:]],
            }
        return result
