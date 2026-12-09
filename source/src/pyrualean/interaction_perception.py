"""Bind RGB instances to executed grasps and measure their response to a lift."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import wraps
from inspect import signature
from time import monotonic

import cv2
import numpy as np

from . import sam3_grasp
from .lift_tracking import selected_motion
from .hosts import robodojo_kinematics as kin, robodojo_tools as tools
from .robodojo import ArmState


class PerceptionFeedback:
    """Shadow the executor; reports are diagnostics, never planner feedback."""
    def __init__(self, kit, phases):
        self.perception = InteractionPerception(kit, phases)
        self.running = False
        self.latest = None
        for name in ('move_to', 'set_gripper'):
            self.instrument(kit.robo, name)

    def instrument(self, robo, name):
        original = getattr(robo, name)
        contract = signature(original, follow_wrapped=False)

        @wraps(original)
        def observed(*args, **kwargs):
            if not self.running:
                return original(*args, **kwargs)
            params = contract.bind(*args, **kwargs); params.apply_defaults()
            arm, grip = params.arguments['arm'], params.arguments['gripper']
            try:
                context = self.perception.before(name, arm, grip)
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                context = None
                self.perception.reports.append({'status':'unknown', 'stage':'before', 'reason':str(exc)})
            # Capture only observations produced by the requested native action.
            # Its arguments, return value and exceptions remain the executor's.
            result, trace = self.perception.capture_move(arm, original, args, kwargs, gripper=grip)
            try:
                self.perception.after(name, arm, grip, result, context, trace=trace)
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                self.perception.reports.append({'status':'unknown', 'stage':'after', 'reason':str(exc)})
            return result

        setattr(robo, name, observed)

    def execute(self, execute, code, **options):
        self.running = True
        try:
            result = execute(code, **options)
        finally:
            self.running = False
        reports = self.perception.take_reports()
        if reports:
            self.latest = reports
        return result


@dataclass(frozen=True)
class CloseObservation:
    hand: ArmState
    step: int
    target: sam3_grasp.GraspTarget | None = None
    staging: dict | None = None
    before: dict | None = None
    reason: str | None = None


class InteractionPerception:
    def __init__(self, kit, phases, active_view=None):
        self.robo = kit.robo
        self.phases = phases
        self.primitives = self.robo._backend.toolkit._primitives
        self.targets = deque(maxlen=8)
        self.commands = {}
        self.closed = {}
        self.closure_frames = {}
        self.carried = {}
        self.reports = []
        self.review_images = []
        self.active_view = active_view
        adapter = kit.evidence_adapter
        self.bind_localizer("locate", lambda text_prompt, *args, **kw: text_prompt)
        self.bind_localizer("locate_candidate", lambda binding_id, candidate_number:
                            adapter.groundings[binding_id]["query"])
        kit._globals["locate_candidate"] = self.robo.locate_candidate
        self.bind_native_observer()

    def bind_native_observer(self):
        """Include internal view/approach actions that bypass public move_to."""
        original = self.robo._stateful

        @wraps(original)
        def observed(tool, params, build):
            arm = params.get('arm')
            enabled = (getattr(self.primitives, 'temporal_tracking', False)
                       and getattr(self.primitives, 'active_instance_id', None) is not None)
            if (not enabled or getattr(self, '_capturing', False)
                    or tool not in ('move_pose', 'grip') or arm not in kin.ARMS):
                return original(tool, params, build)
            result, _ = self.capture_move(arm, original, (tool, params, build), {},
                                          gripper=params.get('gripper'))
            return result

        self.robo._stateful = observed

    def bind_point_queries(self, adapter):
        """A pixel selected inside current OpenVL evidence selects its instance too.

        Native point segmentation can otherwise choose a touching robot part,
        and even a correct surface point never reaches the lift tracker. Reuse
        the uniquely selected existing mask; do not guess a name or resegment.
        """
        original = self.robo.back_project
        retained = set()

        @wraps(original)
        def point(row, col, camera='cam_head'):
            for binding, record in reversed(list(adapter.groundings.items())):
                source = adapter.frame_context(record['source_image_id'])
                if source.get('camera') != camera or not source.get('current_camera_pixels'):
                    continue
                selected=[]
                for number in range(1,len(record['data'].get('boxes') or [])+1):
                    try:
                        _, _, mask, _ = adapter._current_candidate(binding,number)
                    except ValueError:
                        continue
                    r,c=int(row),int(col)
                    if 0<=r<mask.shape[0] and 0<=c<mask.shape[1] and mask[r,c]:
                        selected.append(number)
                if not selected:
                    continue
                # Overlapping hypotheses remain unresolved. A stale/cropped
                # source is already excluded by _current_candidate.
                if len(selected)==1 and (binding,selected[0]) not in retained:
                    self.robo.locate_candidate(binding,selected[0])
                    retained.add((binding,selected[0]))
                    adapter.event('pixel_instance_bound',binding_id=binding,
                                  candidate_number=selected[0],pixel_rc=[int(row),int(col)],camera=camera)
                break
            return original(row,col,camera)

        self.robo.back_project = point

    def bind_localizer(self, name, query_for):
        original = getattr(self.robo, name)

        @wraps(original)
        def locate(*args, **kwargs):
            capture = []
            previous = getattr(self.primitives, "selected_mask_observer", None)

            def observe(obs, camera, mask):
                if previous is not None:
                    previous(obs, camera, mask)
                capture.append((obs, camera, np.array(mask, dtype=bool, copy=True),
                                self.primitives.env.get_status()["step"]))

            self.primitives.selected_mask_observer = observe
            try:
                result = original(*args, **kwargs)
            finally:
                self.primitives.selected_mask_observer = previous
            recovery = getattr(self, 'recover_localization', None)
            if (capture and result.found and result.center_xyz is None and recovery is not None
                    and not getattr(self, '_recovering_localization', False)):
                self._recovering_localization = True
                try:
                    obs, camera, mask, step = capture[-1]
                    fresh = recovery(query_for(*args, **kwargs), obs, camera, mask)
                    if fresh is not None:
                        return fresh
                finally:
                    self._recovering_localization = False
            if capture and result.found and result.center_xyz is not None and result.top_z is not None:
                obs, camera, mask, step = capture[-1]
                query = query_for(*args, **kwargs)
                try:
                    target = sam3_grasp.bind(self.primitives, obs, camera, mask, query,
                                             result.center_xyz, result.top_z, step)
                    target = replace(target, views=getattr(result, "views", 0),
                                     note=getattr(result, "note", None), width=getattr(result, "width_m", None),
                                     instance_id=getattr(result, 'instance_id', None))
                except ValueError:
                    return result
                # A new localization of the same position supersedes its old support.
                self.targets = deque(((t, im) for t, im in self.targets
                                      if not (target.instance_id is not None and t.instance_id == target.instance_id)
                                      and np.linalg.norm(np.subtract(t.center, target.center)) >= .025), maxlen=8)
                self.targets.append((target, obs))
                self.retain_selection(target, obs, camera, mask, step)
            return result

        setattr(self.robo, name, locate)

    def retain_selection(self, target, obs, camera, mask, step):
        """Reuse the selected SAM view before the first subsequent action.

        Selection supplies pixel identity, not material depth. This also works
        when localization and approach occur in the same planner code cell.
        """
        memory = getattr(self.primitives, 'instance_geometry', None)
        identity = target.instance_id
        if memory is None or identity is None:
            return
        view = tools._view(camera, tools._shown(obs))
        image = tools._camera(obs, camera)
        if view is None or image is None:
            return
        from .hosts import robodojo_sight as sight
        robot = sight.robot_pixels(view, tools._shown(obs), own=tools._WRISTS.get(camera),
                                   scale=1., between=False)
        frame = dict(view=view, rgb=image['color'], mask=np.asarray(mask, bool) & ~robot)
        evidence = f'selection:{camera}:{step}'
        memory.retain_view(identity, step, camera, frame, evidence)
        memory.retain_anchors(identity, {}, {camera:frame}, step, evidence)
        self.primitives.active_instance_id = identity

    def before(self, name, arm, grip):
        if grip != self.robo.CLOSE or arm not in kin.ARMS:
            return None
        if name == "move_to" and self.commands.get(arm) == self.robo.CLOSE:
            return None
        hand = self.robo.state().arm(arm)
        step = self.primitives.env.get_status()["step"]
        ranked = sorted((float(np.linalg.norm(np.subtract(target.center, hand.tcp_pos))), index)
                        for index, (target, _) in enumerate(self.targets))
        if not ranked or ranked[0][0] > .085:
            return CloseObservation(hand, step, reason="no_target_near_close")
        nearby = [self.targets[index] for distance, index in ranked
                  if distance <= .085 and distance - ranked[0][0] < .018]
        before = tools._obs(self.primitives)
        if len(nearby) == 1:
            target, staging = nearby[0]
        else:
            try:
                matched = self.confirm_recent_binding(nearby, before, arm)
            except (OSError, RuntimeError, ValueError, cv2.error):
                matched = None
            if matched is None:
                return CloseObservation(hand, step, reason="ambiguous_target_at_close")
            target, staging = matched
        return CloseObservation(hand, step, target, staging, before)

    def confirm_recent_binding(self, nearby, obs, arm):
        """Revalidate the latest selection when older nearby locations still compete."""
        recent = max(nearby, key=lambda item: item[0].step)
        target, _ = recent
        if sum(candidate.step == target.step for candidate, _ in nearby) != 1:
            return None
        if any(candidate.query.casefold() != target.query.casefold() for candidate, _ in nearby):
            return None
        other = "left" if arm == "right" else "right"
        for camera in (f"cam_{arm}_wrist", "cam_head", f"cam_{other}_wrist"):
            view, masks, robot = sam3_grasp.observe(self.primitives, obs, camera, target.query)
            if robot is None:
                continue
            masks = sam3_grasp.clean_masks(masks, robot)
            region = sam3_grasp.expected_region(view, target.surface, robot)
            match, status, overlap = sam3_grasp.associate(region, masks)
            if status == "ambiguous":
                return None
            if match is None or overlap < .55:
                continue
            for candidate, _ in nearby:
                if candidate is target:
                    continue
                previous_region = sam3_grasp.expected_region(view, candidate.surface, robot)
                if previous_region is not None and any(
                        sam3_grasp.iou(previous_region, mask) >= .25
                        and sam3_grasp.iou(masks[match], mask) < .85 for mask in masks):
                    return None
            return recent
        return None

    def capture_move(self, arm, move, args, kwargs, *, gripper=None):
        # Keep a contiguous recent window. The old first-eleven-plus-final
        # sampling skipped the middle of longer motions and lost track identity.
        frames = deque(maxlen=63)  # plus the already measured reference frame
        previous = getattr(self.primitives, "contact_frame", None)
        cameras = ('cam_head', f'cam_{arm}_wrist')

        def capture(obs):
            if previous is not None:
                previous(obs)
            images = {}
            for camera in cameras:
                image = tools._camera(obs, camera)
                if image is not None and image.get('color') is not None:
                    images[camera] = {'color': np.array(image['color'], copy=True)}
            if images:
                frames.append(dict(image_state=deepcopy(tools._shown(obs)), vision=images,
                    native_step=self.primitives.env.get_status()['step'],
                    received_monotonic_s=monotonic(),
                    image_timestamp=obs.get('image_timestamp')))

        self.primitives.contact_frame = capture
        was_capturing = getattr(self, '_capturing', False)
        self._capturing = True
        try:
            result = move(*args, **kwargs)
        finally:
            self.primitives.contact_frame = previous
            self._capturing = was_capturing
        frames = list(frames)
        if getattr(self.primitives, 'temporal_tracking', False):
            from .continuous_observation import update_tracks
            try:
                # KEEP can preserve an open or a closed hand. Use the captured
                # sensor readings rather than treating the command as a state.
                open_hand = bool(frames) and all(tools._opening(f['image_state'], arm) >= .9 for f in frames)
                reports = update_tracks(self.primitives, frames, open_hand=open_hand)
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                reports = [dict(status='unknown', reason='temporal_observer_unavailable', detail=str(exc))]
            event = getattr(self.primitives, 'temporal_event', None)
            if event is not None:
                for report in reports:
                    event('continuous_perception', **report)
        return result, frames

    def after(self, name, arm, grip, result, context, *, trace=()):
        if grip == self.robo.OPEN and result.steps_used > 0:
            self.commands[arm] = grip
            self.closed.pop(arm, None)
            self.closure_frames.pop(arm, None)
            self.carried.pop(arm, None)
            return
        if result.truncated:
            return
        if context is not None and result.steps_used > 0:
            self.commands[arm] = grip
            self.carried.pop(arm, None)
            # A move can issue the first close and lift in one call. Its
            # aperture is available from post-motion state, without another action.
            holding = bool(result.holding) if name == "set_gripper" else None
            self.closed[arm] = (context, holding, name)
            if name == "set_gripper":
                self.closure_frames[arm] = trace
        if name != "move_to" or arm not in self.closed:
            return
        start, holding, closure = self.closed[arm]
        hand = self.robo.state().arm(arm)
        delta = np.subtract(hand.tcp_pos, start.hand.tcp_pos)
        if delta[2] < .035:
            return
        del self.closed[arm]
        closure_frames = self.closure_frames.pop(arm, ())
        target = start.target
        passive_step = self.primitives.env.get_status()["step"]
        still_holding = hand.gripper > tools.HOLD_MIN_OPENING
        if holding is None:
            holding = still_holding
        if target is None:
            evidence = {"status": "unknown", "reason": start.reason}
        else:
            initial_rotation = kin.rot_from_quat(start.hand.eef_quat)
            final_rotation = kin.rot_from_quat(hand.eef_quat)
            rotation = final_rotation @ initial_rotation.T
            start_tcp = np.asarray(start.hand.tcp_pos)
            try:
                evidence = sam3_grasp.verify_lift(
                    self.primitives, target, start.before, delta, holding and still_holding,
                    arm, start.staging, rotation=rotation, start_tcp=start_tcp)
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                evidence = {"status": "unknown", "reason": type(exc).__name__}
            self.targets = deque(((t, im) for t, im in self.targets if t is not target), maxlen=8)
        passive = evidence["status"]
        motion = None
        appearance_conflict = False
        if target is not None and trace and holding and still_holding:
            try:
                motion = selected_motion(self.primitives, target, arm, (start.before, *closure_frames, *trace),
                                         motion_start=len(closure_frames))
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                motion = {"status": "unknown", "reason": type(exc).__name__}
            appearance_conflict = motion.get("appearance", {}).get("carry_appearance_conflict", False)
            if motion["status"] == "stationary":
                evidence = {**evidence, "status": "stationary"}
            elif appearance_conflict and passive == "confirmed":
                evidence = {**evidence, "status": "unknown"}
            elif motion["status"] == "confirmed" and passive != "stationary" and not appearance_conflict:
                # These tracks already originate on the bound preclose instance.
                # Missing post-lift text segmentation is not contrary evidence.
                evidence = {**evidence, "status": "confirmed"}
        competing = any(view.get("competing_instances") for view in evidence.get("views", {}).values())
        active = None
        if (target is not None and evidence["status"] == "unknown" and holding and still_holding
                and self.active_view is not None and evidence.get("views")):
            appearance = (motion or {}).get("appearance", {})
            source_chroma = None
            if any(check["lift_mm"] >= 35 and check["supports_carry"]
                   and check["rest_chroma_distance"] is not None for check in appearance.get("checkpoints", [])):
                source_chroma = appearance.get("source_chroma")
            options = {"source_chroma": source_chroma} if source_chroma is not None else {}
            head = evidence["views"].get("cam_head", {})
            if head.get("rest") == "no_match" and head.get("preclose_overlap", 0.) >= .65 and not competing:
                anchor = (motion or {}).get("active_anchor")
                if anchor is not None:
                    options["motion_anchor"] = anchor
            active_target = target
            wrist = f"cam_{arm}_wrist"
            wrist_reading = evidence["views"].get(wrist, {})
            if wrist_reading.get("preclose_overlap", 0.) >= .60 and "motion_anchor" not in options:
                try:
                    reference = start.staging if wrist_reading.get("reference") == "pregrasp" else start.before
                    surface, _ = sam3_grasp.frozen_surface(self.primitives, target, reference, wrist)
                    if surface is not None:
                        active_target = replace(target, surface=surface)
                except (OSError, RuntimeError, ValueError, cv2.error):
                    pass
            active = self.active_view(arm, active_target, sam3_grasp.carried_surface(
                active_target.surface, delta, rotation, start_tcp), holding and still_holding, **options)
            fresh_appearance = active.get("reading", {}).get("appearance") or {}
            if active.get("accepted") and (
                    not (competing or appearance_conflict) or active["reading"]["status"] == "stationary"
                    or (source_chroma is not None and fresh_appearance.get("supports_carry")
                        and fresh_appearance.get("rest_chroma_distance") is not None)):
                evidence = {"status": active["reading"]["status"], "passive": evidence,
                            "view": active["reading"]}
        if evidence["status"] == "confirmed":
            self.carried[arm] = start
            memory = getattr(self.primitives, 'instance_geometry', None)
            if memory is not None and target is not None:
                def hand_pose(hand):
                    matrix = np.eye(4)
                    matrix[:3, :3] = kin.rot_from_quat(hand.eef_quat)
                    matrix[:3, 3] = hand.tcp_pos
                    return matrix
                memory.attach(target.instance_id, arm, hand_pose(start.hand), hand_pose(hand),
                              center=np.asarray(target.center), surface=target.surface)
        if motion is not None and "active_anchor" in motion:
            motion["tracks_available_for_recheck"] = len(motion.pop("active_anchor")["pixels_xy"])
        report = {"arm": arm, "target": target.query if target else None,
                  "instance_id": getattr(target, 'instance_id', None),
                  "source_step": target.step if target else None,
                  "anchor_xyz_m": list(target.center) if target else None,
                  "closure": closure, "preclose_native_step": start.step,
                  "after_native_step": passive_step, "gripper_holding": holding,
                  "passive_status": passive, "active_view": active,
                  "selected_motion": motion,
                  "status": evidence["status"], "evidence": evidence}
        if target is not None and start.before is not None:
            try:
                frames = [('before_close', start.step, start.before),
                          ('after_lift', self.primitives.env.get_status()['step'], tools._obs(self.primitives))]
                delivered = []
                for phase, step, frame in frames:
                    for camera in ('cam_head', f'cam_{arm}_wrist'):
                        cam = tools._camera(frame, camera)
                        if cam is None or cam.get('color') is None:
                            continue
                        ok, png = cv2.imencode('.png', cv2.cvtColor(cam['color'], cv2.COLOR_RGB2BGR))
                        if not ok:continue
                        label = f'{camera}.{phase}_{step}.png'
                        delivered.append((label, png.tobytes(), dict(phase=phase, native_step=step,
                            camera=camera, instance_id=getattr(target, 'instance_id', None))))
                self.review_images = delivered
                report['comparison_images'] = [label for label, _, _ in delivered]
            except (AttributeError, OSError, RuntimeError, ValueError, cv2.error) as exc:
                report['comparison_images_unavailable'] = type(exc).__name__
        self.reports.append(report)
        self.phases.event("interaction_perception", **report)
        return report

    def take_reports(self):
        reports, self.reports = self.reports, []
        return reports

    def take_review_images(self):
        images = getattr(self, 'review_images', [])
        self.review_images = []
        return images
