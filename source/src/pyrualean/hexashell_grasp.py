"""Execute one instance-bound grasp using native RoboDojo motion and original RGB perception."""

from dataclasses import asdict
import math

from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_tools as tools
from .sam3_grasp import PREGRASP_M, verify_bound_short_lift


SHORT_LIFT_M = .030


class GraspController:
    """Keep manual tabletop closes and unverified transport out of the bound pick path."""

    def __init__(self, robo, perception):
        self.robo = robo
        self.perception = perception
        self._inside_attempt = False
        self._pending = {}
        self._stateful = robo._stateful
        robo._stateful = self._guard_action

    def grasp(self, instance_id, **pose):
        self._inside_attempt = True
        try:
            report = attempt(self.robo, self.perception, instance_id, pending=self._pending, **pose)
        finally:
            self._inside_attempt = False
        if report.get("closed") and report["status"] in {"unknown", "wrong_object"}:
            self._pending.setdefault(report["arm"], None)
        return report

    def verify(self, arm):
        """Recheck the pending short lift from the current cameras without moving the grasping arm."""
        if arm not in self._pending:
            return {"status": "no_pending_lift", "arm": arm}
        reference = self._pending[arm]
        if reference is None:
            return {"status": "unknown", "arm": arm, "reason": "short_lift_incomplete"}
        target, start, holding = reference
        evidence = verify_bound_short_lift(self.perception.primitives, target, arm, start,
                                           self.robo.state().arm(arm), holding)
        if evidence["status"] == "confirmed":
            self._pending.pop(arm, None)
        return evidence

    def _guard_action(self, name, args, build):
        arm = args.get("arm")
        command = args.get("gripper")
        guarded_motion = name in {"move_pose", "grip"} and arm in kin.ARMS
        pending_home = name == "home" and (arm in self._pending or (arm == "both" and self._pending))
        if not self._inside_attempt and pending_home:
            raise ValueError("Lift verification is pending. Release or verify the grasp before homing.")
        if not self._inside_attempt and guarded_motion:
            if arm in self._pending and command != self.robo.OPEN:
                raise ValueError("Lift verification is pending. Observe the grasp or release it before moving this arm.")
            if command == self.robo.CLOSE and not self.perception.host.driver.squeezing(arm):
                x, y, z = args["xyz"] if name == "move_pose" else self.robo.state().arm(arm).tcp_pos
                for thing in self.perception.scene.things():
                    if not thing.found or thing.on != "table" or thing.center_xyz is None or thing.top is None:
                        continue
                    cx, cy, _ = thing.center_xyz
                    if z <= thing.top + PREGRASP_M and math.hypot(x - cx, y - cy) <= PREGRASP_M:
                        raise ValueError(f"Use robo.grasp_instance({str(thing.id)!r}, arm={arm!r}) "
                                         "to pick a measured tabletop target.")
        result = self._stateful(name, args, build)
        if guarded_motion and command == self.robo.OPEN:
            self._pending.pop(arm, None)
        return result


def attempt(robo, perception, instance_id, *, arm, pitch, yaw, roll, pending=None):
    if arm not in kin.ARMS:
        raise ValueError("arm must be left or right")
    report = {"instance_id": str(instance_id), "closed": False}
    try:
        measurement, target = perception.grasp_reference(instance_id)
    except (ValueError, RuntimeError) as exc:
        return {**report, "status": "no_geometry", "reason": str(exc)}
    report["measurement"] = measurement
    if target is None:
        return {**report, "status": "no_geometry"}
    if any("does not fit" in note for note in measurement.get("notes", ())):
        return {**report, "status": "needs_observation", "reason": "cross_view_disagreement"}
    if measurement.get("wrist_view") or "partly hidden" in (measurement.get("height_guess") or ""):
        return {**report, "status": "needs_observation", "reason": "insufficient_visibility"}

    state = robo.state()
    if state.truncated:
        return {**report, "status": "motion_budget_exhausted"}
    driver = perception.host.driver
    arms = [a for a in (arm, *[a for a in kin.ARMS if a != arm]) if driver.holding(a) is not True]
    if not arms:
        return {**report, "status": "no_free_gripper"}
    angles = (pitch, (measurement.get("grasp_yaw") or 0.) if yaw is None else yaw, roll)
    if not all(math.isfinite(v) for v in angles):
        raise ValueError("Grasp orientation must be finite")
    contact = [*target.center[:2], max(target.center[2], kin.TABLE_Z + .015)]
    plan = tools.preview_grasp_path(state, robo.state(0), contact, arms=arms,
                                    angles=angles, approach_m=PREGRASP_M)
    report["preflight"] = plan
    arm = plan["arm"]
    if arm is None:
        return {**report, "status": "kinematic_path_unavailable"}
    report["arm"] = arm
    angles = plan["angles_deg"]
    pregrasp = plan["pregrasp_xyz"]

    def move(xyz, gripper, path="line", orientation=angles):
        # Use the exact wrist orientation already previewed, including any selected half-turn.
        params = dict(arm=arm, xyz=list(xyz), gripper=gripper, path=path,
                      allow_half_turn=False, **dict(zip(("pitch", "yaw", "roll"), orientation, strict=True)))
        return robo._stateful("move_pose", params, lambda result: robo._move(arm, xyz, result))

    def arrived(result):
        return result.reached and not result.blocked and not result.truncated

    def recover(status, result, retreat_xyz, orientation=angles):
        if not result.truncated:
            report["retreat"] = asdict(move(retreat_xyz, robo.OPEN, orientation=orientation))
            report["measurement"] = perception.remeasure(instance_id)
        return {**report, "status": status}

    previous = state.arm(arm)
    hover = move(pregrasp, robo.OPEN, plan["path"])
    report["pregrasp"] = asdict(hover)
    if not arrived(hover):
        return recover("approach_failed", hover, previous.tcp_pos, (previous.pitch, previous.yaw, previous.roll))
    down = move(contact, robo.OPEN)
    report["descent"] = asdict(down)
    if not arrived(down):
        return recover("descent_failed", down, pregrasp)

    closed = robo.set_gripper(arm, robo.CLOSE)
    report.update(closed=True, gripper=asdict(closed))
    state = robo.state()
    if state.truncated:
        return {**report, "status": "motion_budget_exhausted"}
    if not closed.holding:
        return recover("empty", down, pregrasp)

    start = state.arm(arm)
    x, y, z = start.tcp_pos
    lift = move((x, y, z + SHORT_LIFT_M), robo.CLOSE)
    report["short_lift"] = asdict(lift)
    if not arrived(lift):
        return {**report, "status": "unknown", "reason": "short_lift_incomplete"}
    evidence = verify_bound_short_lift(perception.primitives, target, arm, start,
                                       robo.state().arm(arm), closed.holding)
    if pending is not None and evidence["status"] != "confirmed":
        pending[arm] = (target, start, closed.holding)
    return {**report, "status": evidence["status"], "lift_verification": evidence}
