"""Execute one instance-bound grasp using native RoboDojo motion and original RGB perception."""

from collections import Counter
from dataclasses import asdict
from hashlib import blake2b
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


def _prepare(robo, perception, instance_id, *, arm, pitch, yaw, roll, allow_tight=False):
    if arm not in kin.ARMS:
        raise ValueError("arm must be left or right")
    report = {"instance_id": str(instance_id), "closed": False}
    try:
        measurement, target = perception.grasp_reference(instance_id)
    except (ValueError, RuntimeError) as exc:
        return {**report, "status": "no_geometry", "reason": str(exc)}, None
    report["measurement"] = measurement
    if target is None:
        return {**report, "status": "no_geometry"}, None
    if any("does not fit" in note for note in measurement.get("notes", ())):
        return {**report, "status": "needs_observation", "reason": "cross_view_disagreement"}, None
    if measurement.get("wrist_view") or "partly hidden" in (measurement.get("height_guess") or ""):
        return {**report, "status": "needs_observation", "reason": "insufficient_visibility"}, None

    state = robo.state()
    if state.truncated:
        return {**report, "status": "motion_budget_exhausted"}, None
    driver = perception.host.driver
    arms = [a for a in (arm, *[a for a in kin.ARMS if a != arm]) if driver.holding(a) is not True]
    if not arms:
        return {**report, "status": "no_free_gripper"}, None
    angles = (pitch, (measurement.get("grasp_yaw") or 0.) if yaw is None else yaw, roll)
    if not all(math.isfinite(v) for v in angles):
        raise ValueError("Grasp orientation must be finite")
    contact = [*target.center[:2], max(target.center[2], kin.TABLE_Z + .015)]
    higher_z = (target.center[2] + target.top_z) / 2
    higher = [*contact[:2], higher_z] if higher_z > contact[2] + .002 else None
    clearance = perception.grasp_clearance(instance_id, measurement.get("error_estimate_mm"),
                                          allow_tight=allow_tight)
    plan = tools.preview_grasp_path(state, robo.state(0), contact, arms=arms,
                                    angles=angles, approach_m=PREGRASP_M, clearance=clearance,
                                    higher_contact=higher)
    rejected = plan.pop("candidates")
    plan["rejected_counts"] = dict(Counter(
        c["failed_stage"] if c["failed_stage"] in {"pregrasp", "descent"} else c.get("reason") or c["failed_stage"]
        for c in rejected
    ))
    plan["rejection_examples"] = list({c["failed_stage"]: c for c in reversed(rejected)}.values())
    report["preflight"] = plan
    if not plan["feasible"]:
        if "jaw_clearance_uncertain" in plan["rejected_counts"]:
            return {**report, "status": "needs_observation", "reason": "jaw_clearance_uncertain"}, None
        return {**report, "status": "no_feasible_grasp"}, None
    report["measurement_step"] = target.step
    for candidate in plan["feasible"]:
        fingerprint = (str(instance_id), target.step, candidate["arm"], candidate["angles_deg"],
                       candidate["contact_xyz"], candidate["pregrasp_xyz"], allow_tight)
        candidate["candidate_id"] = blake2b(repr(fingerprint).encode(), digest_size=8).hexdigest()
    plan.update(plan["feasible"][0])
    return {**report, "status": "grasp_candidates"}, (state, target, clearance)


def preview(robo, perception, instance_id, **pose):
    """Return ranked paths without moving, using the current HexaShell observation."""
    report, _ = _prepare(robo, perception, instance_id, **pose)
    return report


def attempt(robo, perception, instance_id, *, arm, pitch, yaw, roll, pending=None,
            candidate_id=None, allow_tight=False):
    report, prepared = _prepare(robo, perception, instance_id, arm=arm, pitch=pitch, yaw=yaw, roll=roll,
                                allow_tight=allow_tight)
    if prepared is None:
        return report
    state, target, clearance = prepared
    options = report["preflight"]["feasible"]
    plan = options[0] if candidate_id is None else next((c for c in options if c["candidate_id"] == candidate_id), None)
    if plan is None:
        return {**report, "status": "stale_grasp_preview"}
    report["selected_candidate"] = plan["candidate_id"]
    arm = plan["arm"]
    report["arm"] = arm
    angles = plan["angles_deg"]
    pregrasp = plan["pregrasp_xyz"]
    contact = plan["contact_xyz"]

    def move(xyz, gripper, path="line", orientation=angles, *, check=None):
        # Use the exact wrist orientation already previewed, including any selected half-turn.
        params = dict(arm=arm, xyz=list(xyz), gripper=gripper, path=path,
                      allow_half_turn=False, **dict(zip(("pitch", "yaw", "roll"), orientation, strict=True)))
        primitives = perception.primitives
        previous_check = getattr(primitives, "grasp_path_check", None)
        if check is not None:
            primitives.grasp_path_check = lambda side, q, ways: clearance.path_clearance(side, q, ways, closing=check)
        try:
            return robo._stateful("move_pose", params, lambda result: robo._move(arm, xyz, result))
        finally:
            if check is not None:
                if previous_check is None:
                    del primitives.grasp_path_check
                else:
                    primitives.grasp_path_check = previous_check

    def arrived(result):
        return result.reached and not result.blocked and not result.truncated

    def recover(status, result, retreat_xyz, orientation=angles):
        if not result.truncated:
            report["retreat"] = asdict(move(retreat_xyz, robo.OPEN, orientation=orientation))
            report["measurement"] = perception.remeasure(instance_id)
        return {**report, "status": status}

    previous = state.arm(arm)
    hover = move(pregrasp, robo.OPEN, plan["path"], check=False)
    report["pregrasp"] = asdict(hover)
    if not arrived(hover):
        return recover("approach_failed", hover, previous.tcp_pos, (previous.pitch, previous.yaw, previous.roll))
    opening = clearance.opening_at(robo.state().arm(arm).gripper)
    if opening < plan["required_opening_m"] - 1e-7:
        opened = robo.set_gripper(arm, robo.OPEN)
        report["gripper_open"] = asdict(opened)
        if clearance.opening_at(opened.opening) < plan["required_opening_m"] - 1e-7:
            return {**report, "status": "opening_insufficient"}
    down = move(contact, robo.OPEN, check=True)
    report["descent"] = asdict(down)
    if not arrived(down):
        return recover("descent_failed", down, pregrasp)
    hand = robo.state().arm(arm)
    fit = clearance.contact_clearance(clearance.chains[arm].grasp_pose(hand.joints), opening=hand.gripper)
    report["reached_jaw_fit"] = fit
    if fit.get("reason"):
        return recover("contact_clearance_failed", down, pregrasp)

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
