"""Task-directed wrist observations and tabletop mug repositioning."""

from collections import deque
from copy import deepcopy

import numpy as np

from . import sam3_grasp
from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools
from .outcome_verification import finite, vector

STAGING_CHECK_LIFT_M = .065

PROMPT = """For a hanging task, use inspect_mug(points, arm=..., phase=...) when the next
action depends on a feature the current view cannot resolve. Supply estimated world XYZ
points: for phase='grasp', the handle and a point on the intended finger entry or nearby
obstacle; for phase='hang', the held handle opening and the intended hook tip. 'arm' is the
grasping/holding arm; the other wrist moves, captures head and wrist RGB, then withdraws.
To triangulate corresponding pixels, use restore=False, measure_points on the returned
snapshot_id, then call restore_mug_view() before touching the object. After withdrawal,
obtain a fresh binding before acting. Check the images for usable space or alignment.
{restage}Check the actual hanging result after releasing and withdrawing."""

RESTAGE_PROMPT = """If the wrist shows direct handle access is physically blocked, bind the
same mug again in the current head image. Use stage_mug(binding_id, candidate_number,
arm=..., body_xyz=[x,y,z], body_yaw=..., pad_xy=[x,y], pad_yaw=...) once to grip an exposed
part of the body, lift, turn and set it down upright. body_xyz is the finger-pad midpoint
for an overhead body grip. Choose a visibly empty patch of the table with room for the
mug and its handle, with an unobstructed route above the table. pad_yaw is the final
gripper heading. Set carry_lift_m if the default 11 cm lift does not clear the route.
Check the result and capture fresh views before planning a new handle grip.
If status is lift_unconfirmed or transport_incomplete, inspect the hand and scene
before moving again. The result does not authorize closing on a new target.
"""


def other_arm(arm):
    if arm not in kin.ARMS:
        raise ValueError("arm must be left or right")
    return "left" if arm == "right" else "right"


def anchors(arm, joints):
    return np.array([frame[:3, 3] for frame in kin.frames(arm, joints)[2:]]
                    + [kin.tcp(kin.fk(arm, joints))])


def clear_path(arm, joints, segments, stationary, home):
    """Check each segment and sample both arms' link clearance before moving."""
    idle = other_arm(arm)
    fixed = anchors(idle, stationary)
    for xyz, angles, path in segments:
        goal, _ = tools._target(arm, joints, xyz, *angles)
        ways, _, error, note = tools._plan(arm, joints, goal, path, {arm: home})
        if not ways or error or note:
            return False
        for q in ways:
            if np.min(np.linalg.norm(anchors(arm, q)[:, None] - fixed, axis=2)) < .09:
                return False
        joints = ways[-1]
    return True


def select_view(arm, initial, stationary, points, phase, previous=()):
    """Keep both landmarks in frame and improve their projected separation."""
    midpoint = points.mean(axis=0)
    side = 1 if arm == "right" else -1
    options = []
    mount = np.asarray(sight.WRIST_MOUNT)
    for dx, dy in ((.10, -.22), (.20, -.11), (.055, -.25), (-.075, -.23), (.22, .035)):
        for height in (.15, .23):
            position = midpoint + [side * dx, dy, height]
            backwards = (position - midpoint) / np.linalg.norm(position - midpoint)
            right = np.cross([0., 0., 1.], backwards)
            right /= np.linalg.norm(right)
            up = np.cross(backwards, right)
            for x_axis, y_axis in ((right, up), (-right, -up)):
                rotation = np.column_stack((x_axis, y_axis, backwards)) @ mount[:3, :3].T
                flange = position - rotation @ mount[:3, 3]
                xyz = flange + kin.TCP_OFFSET * rotation[:, 0]
                if xyz[2] < kin.TABLE_Z + .10 or any(np.linalg.norm(position - old) < .035 for old in previous):
                    continue
                view = sight.wrist_view([*flange, *kin.quat_wxyz(rotation)])
                row, col, depth = view.project(points)
                edge = min(row.min(), col.min(), view.shape[0] - row.max(), view.shape[1] - col.max())
                if depth.min() <= .06 or edge < 25:
                    continue
                separation = float(np.hypot(np.ptp(row), np.ptp(col)))
                # Lower viewpoints expose vertical alignment to the hook.
                score = separation + .08 * min(edge, 110.) - (20. * height if phase == "hang" else 0.)
                options.append((score, xyz, kin.angles(rotation), position))
    home_angles = (initial.pitch, initial.yaw, initial.roll)
    for _, xyz, angles, position in sorted(options, key=lambda option: option[0], reverse=True):
        outgoing = (xyz, angles, "line")
        returning = (initial.tcp_pos, home_angles, "line")
        if clear_path(arm, initial.joints, (outgoing, returning), stationary.joints, initial.joints):
            return outgoing, returning, position
    return None


def moved(result):
    return result.reached and not (result.blocked or result.ik_error or result.truncated)


def command(robo, arm, segment, gripper=0):
    xyz, (pitch, yaw, roll), path = segment
    # Use the native ledger entry with an exact camera/gripper orientation.
    params = dict(xyz=list(xyz), arm=arm, pitch=pitch, yaw=yaw, roll=roll,
                  path=path, gripper=gripper, allow_half_turn=False)
    result = robo._stateful("move_pose", params, lambda payload: robo._move(arm, xyz, payload))
    return moved(result)


class MugStaging:
    def __init__(self, adapter, phases):
        self.adapter = adapter
        self.phases = phases
        self.robo = adapter.kit.robo
        self.primitives = self.robo._backend.toolkit._primitives
        self.receipts = deque(maxlen=6)
        self.view_return = None
        self.view_history = deque(maxlen=8)

    def publish(self, operation, status, **values):
        report = {"operation": operation, "status": status, **values}
        self.receipts.append(deepcopy(report))
        self.phases.event(operation, **{key: value for key, value in report.items() if key != "operation"})
        return report

    def inspect_mug(self, points, *, arm, phase, restore=True):
        camera_arm = other_arm(arm)
        if self.view_return is not None:
            raise ValueError("Restore the current observation wrist before requesting another view")
        if type(restore) is not bool:
            raise ValueError("restore must be a boolean")
        if phase not in ("grasp", "hang"):
            raise ValueError("phase must be grasp or hang")
        if not isinstance(points, (list, tuple)) or len(points) != 2:
            raise ValueError("Provide two world XYZ landmarks")
        points = np.array([vector(point, "landmark") for point in points])
        if not .008 <= np.linalg.norm(points[0] - points[1]) <= .24:
            raise ValueError("Landmarks must be 8–240 mm apart")
        state = self.robo.state()
        observer, holder = state.arm(camera_arm), state.arm(arm)
        camera = f"cam_{camera_arm}_wrist"
        fields = dict(phase=phase, camera=camera, source_step=state.step)
        if state.truncated or observer.gripper < .90:
            return self.publish("inspect_mug", "observer_unavailable", **fields)
        midpoint = points.mean(axis=0)
        previous = [camera_pos for p, a, focus, camera_pos in self.view_history
                    if phase == p and camera_arm == a and np.linalg.norm(midpoint - focus) < .05]
        plan = select_view(camera_arm, observer, holder, points, phase, previous)
        if plan is None:
            return self.publish("inspect_mug", "no_clear_view", **fields)
        outgoing, returning, position = plan
        snapshot = None
        restored = False
        try:
            if command(self.robo, camera_arm, outgoing):
                snapshot = self.phases.observe_scene(cameras=["cam_head", camera])
                self.view_history.append((phase, camera_arm, midpoint, position))
        finally:
            if restore or snapshot is None:
                restored = not self.robo.state().truncated and command(self.robo, camera_arm, returning)
            else:
                self.view_return = (camera_arm, returning)
        status = "observed" if snapshot and (restored or self.view_return) else (
            "view_incomplete" if restored else "restore_failed")
        return self.publish("inspect_mug", status, **fields, observation=snapshot,
                            landmarks_xyz_m=points.tolist(), after_step=self.robo.state().step,
                            wrist_restored=restored)

    def restore_mug_view(self):
        if self.view_return is None:
            raise ValueError("No observation wrist to restore")
        arm, returning = self.view_return
        state = self.robo.state()
        observer, holder = state.arm(arm), state.arm(other_arm(arm))
        can_restore = (not state.truncated and observer.gripper >= .90
                       and clear_path(arm, observer.joints, (returning,), holder.joints, observer.joints))
        restored = can_restore and command(self.robo, arm, returning)
        if restored:
            self.view_return = None
        return self.publish("restore_mug_view", "restored" if restored else "restore_failed", arm=arm)

    def stage_mug(self, binding_id, candidate_number, *, arm, body_xyz, body_yaw, pad_xy, pad_yaw,
                  carry_lift_m=.11):
        if self.view_return is not None:
            raise ValueError("Restore the observation wrist before staging the mug")
        idle = other_arm(arm)
        contact = vector(body_xyz, "body_xyz")
        pad = np.asarray(pad_xy, dtype=float)
        if pad.shape != (2,) or not np.isfinite(pad).all():
            raise ValueError("pad_xy must be two finite world coordinates")
        if not all(map(finite, (body_yaw, pad_yaw))):
            raise ValueError("Yaw values must be finite angles in degrees")
        if not finite(carry_lift_m) or not .08 <= carry_lift_m <= .20:
            raise ValueError("carry_lift_m must be between 0.08 and 0.20 metres")
        turn = (float(pad_yaw) - float(body_yaw) + 180.) % 360. - 180.
        if not kin.TABLE_Z + .020 <= contact[2] <= kin.TABLE_Z + .125 or abs(turn) > 120.:
            raise ValueError("Use an upright mug body grasp and a yaw change of at most 120 degrees")
        if not all(lo + .085 <= v <= hi - .085 for v, (lo, hi) in zip(pad, (kin.TABLE_X, kin.TABLE_Y))):
            raise ValueError("Use a pad away from the table edges")
        native_step = self.primitives.env.get_status()["step"]
        source, _, mask, _ = self.adapter._current_candidate(binding_id, candidate_number)
        if source["camera"] != "cam_head":
            raise ValueError("Bind the mug in the current head camera")
        geometry = self.adapter.locate_candidate(binding_id, candidate_number)
        fields = dict(arm=arm, binding_id=binding_id, candidate_number=candidate_number,
                      source_step=source["source_step"])
        if geometry.center_xyz is None or geometry.top_z is None:
            return self.publish("stage_mug", "no_geometry", **fields)
        obs = tools._obs(self.primitives)
        # The initial mask binds the instance. Its original spatial descriptor
        # (such as "leftmost") can stop applying once the robot moves it.
        target = sam3_grasp.bind(self.primitives, obs, "cam_head", mask, "mug",
                                 geometry.center_xyz, geometry.top_z, native_step)
        return self.stage_target(target, fields, contact, body_yaw, pad, turn, carry_lift_m)

    def stage_target(self, target, fields, contact, body_yaw, pad, turn, carry_lift_m=.11):
        arm = fields["arm"]
        idle = other_arm(arm)
        obs = tools._obs(self.primitives)
        if (np.linalg.norm(contact[:2] - np.asarray(target.center[:2])) > .035
                or contact[2] > target.top_z + .005):
            raise ValueError("Body grasp must be near the selected mug center and below its top")
        if np.linalg.norm(pad - contact[:2]) < .12:
            raise ValueError("Use a clear pad at least 12 cm from the starting grasp")
        if not self.clear_pad(obs, contact, pad):
            return self.publish("stage_mug", "pad_not_clear", **fields)
        src_angles, dst_angles = (90., float(body_yaw), 0.), (90., float(body_yaw) + turn, 0.)
        lift = contact + [0., 0., STAGING_CHECK_LIFT_M]
        above = contact + [0., 0., carry_lift_m]
        drop = np.r_[pad, contact[2] + .003]
        high_pad = np.r_[pad, above[2]]
        rotate = (above, dst_angles, "line")
        travel = (high_pad, dst_angles, "line")
        lower = (drop, dst_angles, "line")
        retreat = (high_pad, dst_angles, "line")
        transport = ((above, src_angles, "line"), rotate, travel, lower)
        state = self.robo.state()
        current = state.arm(arm)
        stages = ((contact + [0., 0., sam3_grasp.PREGRASP_M], src_angles, "auto"),
                  (contact, src_angles, "line"), (lift, src_angles, "line"), *transport, retreat)
        if state.truncated or current.gripper < .90:
            return self.publish("stage_mug", "grasp_arm_unavailable", **fields)
        if not clear_path(arm, current.joints, stages, state.arm(idle).joints,
                          self.robo.state(0).arm(arm).joints):
            return self.publish("stage_mug", "no_clear_staging_path", **fields)
        grasp = sam3_grasp.execute(
            self.primitives, target, arm, contact, src_angles,
            lambda xyz, grip, path: command(self.robo, arm, (xyz, src_angles, path), grip),
            lambda grip: self.robo.set_gripper(arm, grip).holding,
            lambda: self.robo.state().arm(arm).tcp_pos, verify=True, lift_m=STAGING_CHECK_LIFT_M,
        )
        fields["grasp"] = grasp
        if grasp["status"] != "confirmed":
            return self.publish("stage_mug", "lift_unconfirmed", **fields)
        for index, segment in enumerate(transport):
            if not command(self.robo, arm, segment, 1):
                return self.publish("stage_mug", "transport_incomplete", **fields, segment=index)
            if self.robo.state().arm(arm).gripper <= tools.HOLD_MIN_OPENING:
                return self.publish("stage_mug", "object_lost", **fields, segment=index)
        opened = self.robo.set_gripper(arm, -1)
        if opened.truncated or opened.opening < .90:
            return self.publish("stage_mug", "release_incomplete", **fields)
        if not command(self.robo, arm, retreat, -1):
            return self.publish("stage_mug", "retreat_incomplete", **fields)
        evidence = self.observe_pad(target, contact, drop, turn, arm)
        snapshot = self.phases.observe_scene(cameras=["cam_head", f"cam_{arm}_wrist"])
        return self.publish("stage_mug", evidence["status"], **fields, pad_xy_m=pad.tolist(),
                            yaw_change_deg=turn, evidence=evidence, observation=snapshot)

    def clear_pad(self, obs, contact, pad):
        # Known tabletop coordinates give an image region to verify in the head RGB.
        # Reject competing mugs in the destination area. Other fixtures and the
        # carried object's swept volume are checked by the executor in the images.
        view, masks, robot = sam3_grasp.observe(self.primitives, obs, "cam_head", "mug")
        if view is None or robot is None:
            return False
        offsets = np.array([[-.075, -.075], [-.075, .075], [.075, -.075], [.075, .075]])
        footprint = np.column_stack((pad + offsets, np.full(4, contact[2])))
        expected = sam3_grasp.expected_region(view, footprint, robot)
        return expected is not None and not any(np.count_nonzero(m & expected) >= 12 for m in masks)

    def observe_pad(self, target, contact, drop, turn, arm):
        obs = tools._obs(self.primitives)
        rotation = kin.orientation(0., turn - 90., 0.)
        top = (target.surface - contact) @ rotation.T + drop
        readings = {}
        for camera in ("cam_head", f"cam_{arm}_wrist", f"cam_{other_arm(arm)}_wrist"):
            view, masks, robot = sam3_grasp.observe(self.primitives, obs, camera, target.query)
            if view is None or robot is None:
                continue
            cleaned = sam3_grasp.clean_masks(masks, robot)
            destination = sam3_grasp.expected_region(view, top, robot)
            origin = sam3_grasp.expected_region(view, target.surface, robot)
            _, new_status, overlap = sam3_grasp.associate(destination, cleaned)
            _, old_status, _ = sam3_grasp.associate(origin, cleaned)
            readings[camera] = dict(pad_match=new_status, original_match=old_status, pad_overlap=overlap)
        placed = any(r["pad_match"] == "matched" and r["pad_overlap"] >= .40 for r in readings.values())
        conflict = any(r["original_match"] in ("matched", "ambiguous") for r in readings.values())
        status = "staged" if placed and not conflict else "placement_unconfirmed"
        return dict(status=status, views=readings)


def install(adapter, phases, *, restage):
    helper = MugStaging(adapter, phases)
    names = ("inspect_mug", "restore_mug_view", "stage_mug") if restage else ("inspect_mug", "restore_mug_view")
    for name in names:
        method = getattr(helper, name)
        adapter.kit._globals[name] = method
        setattr(adapter.kit.robo, name, method)
    return helper
