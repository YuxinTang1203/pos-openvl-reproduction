"""Task-local physical outcome checks from public calibrated RGB and robot state."""

from collections import deque
from copy import deepcopy
from numbers import Real

import numpy as np

from .hosts.robodojo_kinematics import rot_from_quat

PROMPT = """
# Physical outcome checks for RoboDojo
Use only where the answer could change the next action. A check is read-only.
1. Capture views with observe_scene(cameras=['cam_head','cam_right_wrist']).
   Inspect the delivered images, then call sample_outcome(snapshot_id, matches)
   with named points and original [row, col] pixels from two or three views.
   Match the same actual surface point, not independently chosen mask centres.
   Save the returned sample_id in Python before moving. Repeat for the later view.
   Keep OpenVL locate for selecting the correct instance and coarse approach.
   When the arm, angles, or path are uncertain, call preview_motion(xyz,
   candidates=[{'arm':'left','pitch':75,'yaw':0,'path':'line'}, ...]).
   It evaluates the requested candidates with the native planner and reports
   reachable poses or planned endpoint errors before any robot motion.
   Before precise motion, use move_to_landmark(sample_id, 'target',
   offset_xyz_m=[dx,dy,dz], tolerance_m=..., arm=...) to move the TCP to the
   measured landmark plus a planned world-frame offset. Supply the clearance
   offset and tolerance required by the action. Unknown or stale evidence
   cannot move the arm. The motion keeps the gripper command unchanged and
   returns a new observation. Inspect the motion and precision_status before
   relying on the final TCP position. Check the object or contact separately.
   Verify arbitrary target relationships with verify_relation(sample_id,
   'moving_part', 'reference_part', expected_delta_xyz_m=[dx,dy,dz],
   tolerance_xyz_m=[tx,ty,tz]). The delta is moving part minus reference part,
   in world metres. Use null on axes that do not constrain this action.
   Pass the same arguments in require_relation={...} to move_to_landmark
   when movement depends on the relation. If a feature is unclear, capture
   another useful view or defer the dependent action. Preserve target identity.
2. After closing, sample the intended object's visible 'target' feature near the
   fingers. After a lift, sample the same feature again. Call
   verify_lift(before_id, after_id, arm='right', min_lift_m=0.1) (use the task's
   required lift). This checks upward object movement and relative motion at the
   gripper. A close report alone describes the fingers, not object identity.
3. After opening, sample the placed object's 'contact' feature. After retreat,
   sample the same 'contact' and the intended counterpart 'support' on the
   support surface. Call verify_placement(released_id, retreated_id, arm='right').
   Use it for a visible placement on a horizontal support. It checks stability
   and proximity to the selected support position after withdrawing the gripper.
   If the material features are occluded or ambiguous, leave the result unknown.
4. For upright insertion before release, sample 'tip', 'axis_point' (a second
   physical point on the tube centreline toward the cap), and 'rim' (the centre
   of the intended hole at the rim plane). Call verify_insert(sample_id,
   max_lateral_m=..., min_depth_m=..., max_tilt_deg=...) using task tolerances.
   A matched rim centre is a geometric landmark, not a material surface.
   Use the insert-feature tools if helpful to identify geometric landmarks;
   skip the manual check if the landmarks cannot be matched. Recheck after
   release for support. This pre-release check can only establish consistency
   with the supplied geometric criteria.
Use current physical_outcomes and their RGB source IDs. 'consistent' is
conditional on the selected features and visual tolerances. 'contradicted'
calls for a targeted correction or recovery. 'unknown' preserves the unresolved
question. A later robot action makes the conclusion historical.
If fresh motion feedback says IK refused with zero steps, use its reported
alternative or change the path, pose, or arm; don't claim execution or rerun
the same request unchanged. After a short or blocked move, check what the
object actually did before repeating it. Task completion still needs the
original PoS review of all obligations.
""".strip()


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value)


def positive(value, name):
    if not finite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def vector(value, name):
    if (not isinstance(value, (tuple, list, np.ndarray)) or np.shape(value) != (3,)
            or not all(map(finite, value))):
        raise ValueError(f"{name} must be three finite numbers")
    return np.asarray(value, dtype=float)


def measure_condition(value, uncertainty, threshold, *, minimum=False):
    """Compare an entire uncertainty band with a one-sided threshold."""
    if minimum:
        value, threshold = -value, -threshold
    if value + uncertainty <= threshold:
        return "consistent"
    if value - uncertainty > threshold:
        return "contradicted"
    return "unknown"


def combined(checks):
    if "contradicted" in checks.values():
        return "contradicted"
    return "consistent" if all(grade == "consistent" for grade in checks.values()) else "unknown"


def position(sample, feature):
    point = sample["points"].get(feature, {})
    if point.get("status") != "ok":
        raise LookupError(f"unmeasured feature {feature}")
    return np.asarray(point["xyz_m"], dtype=float), 2 * np.asarray(point["std_xyz_m"], dtype=float)


class OutcomeVerification:
    def __init__(self, kit, phases):
        self.robo = kit.robo
        self.phases = phases
        self.samples = {}
        self.serial = 0
        self.outcomes = deque(maxlen=4)

    def sample_outcome(self, snapshot_id, matches):
        """Retain calibrated feature measurements from the current captured views."""
        measurement = self.phases.measure_points(snapshot_id, matches)
        snapshot = self.phases.snapshots[snapshot_id]
        self.serial += 1
        key = f"outcome_sample_{self.serial:04d}"
        sample = {
            "sample_id": key, "snapshot_id": snapshot_id, "stamp": snapshot["stamp"],
            "state": deepcopy(snapshot["summary"]["state"]), "points": measurement["points"],
            "source_cameras": list(measurement["sources"]),
        }
        self.samples[key] = sample
        if len(self.samples) > 16:
            del self.samples[next(iter(self.samples))]
        self.phases.event("outcome_sample", sample_id=key, **measurement)
        return {k: deepcopy(sample[k]) for k in
                ("sample_id", "snapshot_id", "points", "source_cameras")}

    def current(self, sample_id):
        sample = self.samples.get(sample_id)
        if sample is None:
            raise ValueError("Unknown or expired outcome sample")
        if self.phases.stamp() != sample["stamp"]:
            raise ValueError("Outcome sample is stale; capture the current state")
        # Recheck the original RGB as well as the action stamp. Cameras or scene
        # pixels can update without a new call on some hosts.
        self.phases.check_snapshot(sample["snapshot_id"], sample["source_cameras"])
        return sample

    def pair(self, before_id, after_id):
        after = self.current(after_id)
        before = self.samples.get(before_id)
        if before is None:
            raise ValueError("Unknown or expired earlier outcome sample")
        if before["stamp"][0] >= after["stamp"][0]:
            raise ValueError("Use two observations in chronological order, separated by robot motion")
        return before, after

    def publish(self, kind, samples, checks, values, *, reason=None):
        status = combined(checks) if checks else "unknown"
        sources = [
            {"sample_id": sample["sample_id"], "snapshot_id": sample["snapshot_id"],
             "step": sample["stamp"][0], "action_revision": sample["stamp"][1],
             "cameras": sample["source_cameras"]}
            for sample in samples
        ]
        guidance = {
            "lift": ("Check the task's remaining obligations.",
                     "Reobserve the intended target and adjust the grasp or lift.",
                     "Obtain a clearer view of target motion relative to the gripper."),
            "placement": ("Check the remaining obligations before continuing.",
                          "Find and correct the released object's position before building on it.",
                          "Observe the released object and its support after withdrawing."),
            "insert": ("Use the planned release decision and then recheck actual support.",
                       "Correct the relevant offset, depth or angle before release.",
                       "Resolve the missing tip, rim or axis evidence before accepting alignment."),
            "relation": ("Use the observed relation to decide whether the planned stage is ready.",
                         "Correct the measured component that lies outside its tolerance.",
                         "Reobserve the unclear landmark from a useful calibrated view."),
        }
        decision = dict(zip(("consistent", "contradicted", "unknown"), guidance[kind], strict=True))
        next_decision = decision[status]
        if kind == "lift" and checks.get("target_height") == "unknown" and checks.get("moves_with_gripper") == "consistent":
            next_decision = ("The measured lift is near the required height. Consider a feasible "
                             "additional lift or a view with more precise height evidence.")
        if kind == "placement" and status == "unknown" and checks.get("gripper_withdrawn") == "unknown":
            next_decision = "When feasible, withdraw farther and reobserve the object and support."
        payload = {"kind": kind, "status": status, "checks": checks, "measurements": values,
                   "reason": reason, "sources": sources, "next_decision": next_decision,
                   "scope": "Conditional on selected RGB feature correspondences and calibration."}
        self.phases.event("physical_outcome", outcome=payload)
        record = self.robo._ledger.open(f"verify_{kind}", {}, stateful=False)
        record.ok = True
        record.summary = deepcopy(payload)
        self.outcomes.append(deepcopy(payload))
        return deepcopy(payload)

    def verify_relation(self, sample_id, moving, reference, *, expected_delta_xyz_m,
                        tolerance_xyz_m):
        """Compare two measured landmarks on the requested world axes."""
        if not all(isinstance(name, str) and name.strip() for name in (moving, reference)) or moving == reference:
            raise ValueError("Use two distinct named landmarks")
        expected = vector(expected_delta_xyz_m, "expected_delta_xyz_m")
        if (not isinstance(tolerance_xyz_m, (tuple, list)) or len(tolerance_xyz_m) != 3
                or all(tolerance is None for tolerance in tolerance_xyz_m)):
            raise ValueError("Supply three tolerances with at least one positive value")
        tolerances = [None if v is None else positive(v, "tolerance_xyz_m") for v in tolerance_xyz_m]
        sample = self.current(sample_id)
        values = {"moving": moving, "reference": reference, "expected_delta_xyz_m": expected.tolist(),
                  "tolerance_xyz_m": tolerances}
        try:
            first, first_bound = position(sample, moving)
            second, second_bound = position(sample, reference)
        except LookupError as exc:
            return self.publish("relation", (sample,), {}, values, reason=str(exc))
        delta = first - second
        bound = first_bound + second_bound
        checks = {axis: measure_condition(abs(delta[i] - expected[i]), bound[i], tolerance)
                  for i, (axis, tolerance) in enumerate(zip("xyz", tolerances)) if tolerance is not None}
        values.update(delta_xyz_m=delta.tolist(), uncertainty_xyz_m=bound.tolist())
        return self.publish("relation", (sample,), checks, values)

    def preview_motion(self, position, *, candidates):
        """Evaluate proposed unchanged-gripper motion using the native planner."""
        from .hosts import robodojo_kinematics as kin, robodojo_tools as tools

        xyz = vector(position, "position").tolist()
        if not isinstance(candidates, (list, tuple)) or not 1 <= len(candidates) <= 8:
            raise ValueError("Supply one to eight motion candidates")
        options = []
        for item in candidates:
            if not isinstance(item, dict) or set(item) - {"arm", "pitch", "yaw", "roll", "path"}:
                raise ValueError("Each candidate takes arm, pitch, yaw, roll and path")
            arm, path = item.get("arm", "right"), item.get("path", "auto")
            angles = [item.get(axis) for axis in ("pitch", "yaw", "roll")]
            if arm not in kin.ARMS or path not in ("auto", "line", "joint") or not all(
                a is None or finite(a) for a in angles
            ):
                raise ValueError("Expected a known arm and path with finite angles or None")
            options.append((arm, path, angles))
        stamp = self.phases.stamp()
        state, home = self.robo.state(), self.robo.state(0)
        start = {arm: home.arm(arm).joints for arm in kin.ARMS}
        previews = []
        for arm, path, angles in options:
            joints = state.arm(arm).joints
            target, want = tools._target(arm, joints, xyz, *angles)
            ways, taken, reason, note = tools._plan(arm, joints, target, path, start)
            item = {"arm": arm, "path": path, "pitch": want[0], "yaw": want[1], "roll": want[2],
                    "planned_path": taken, "status": "unreachable" if reason is not None else "planned",
                    "reason": reason, "note": note}
            if ways:
                end = kin.fk(arm, ways[-1])
                item.update(tcp_error_m=float(np.linalg.norm(np.asarray(kin.tcp(end)) - xyz)),
                            orientation_error_deg=float(kin.rotation_error(end[:3, :3], target[:3, :3])))
            previews.append(item)
        if self.phases.stamp() != stamp:
            raise ValueError("Scene changed during motion precheck")
        result = {"source_step": stamp[0], "target_xyz_m": xyz, "candidates": previews}
        self.phases.event("motion_preview", **result)
        return result

    def move_to_landmark(self, sample_id, landmark, *, offset_xyz_m, tolerance_m,
                         arm="right", pitch=None, yaw=None, roll=None, path="auto", cameras=None,
                         require_relation=None):
        """Issue one observation-bound move without changing the gripper command."""
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        if not isinstance(landmark, str) or not landmark.strip():
            raise ValueError("Supply a named landmark from the sample")
        offset = vector(offset_xyz_m, "offset_xyz_m")
        tolerance = positive(tolerance_m, "tolerance_m")
        sample = self.current(sample_id)
        source = {"sample_id": sample_id, "landmark": landmark, "source_step": sample["stamp"][0]}
        if require_relation is not None:
            if (not isinstance(require_relation, dict) or set(require_relation) !=
                    {"moving", "reference", "expected_delta_xyz_m", "tolerance_xyz_m"}):
                raise ValueError("require_relation takes the named verify_relation arguments")
            relation = self.verify_relation(sample_id, **require_relation)
            source["required_relation"] = relation
            if relation["status"] != "consistent":
                result = {**source, "status": "not_executed", "reason": "relation_not_established"}
                self.phases.event("landmark_action", **result)
                return result
        try:
            point, bound = position(sample, landmark)
        except LookupError as exc:
            result = {**source, "status": "not_executed", "reason": str(exc)}
        else:
            uncertainty = float(np.linalg.norm(bound))
            if uncertainty > tolerance:
                result = {**source, "status": "not_executed", "reason": "position_too_uncertain",
                          "uncertainty_m": uncertainty, "tolerance_m": tolerance}
            else:
                destination = (point + offset).tolist()
                result = self.phases.move_and_observe(
                    destination, arm=arm, pitch=pitch, yaw=yaw, roll=roll, path=path,
                    cameras=sample["source_cameras"] if cameras is None else cameras,
                )
                final = result["motion"].get("final_xyz")
                error = (None if final is None else
                         float(np.linalg.norm(vector(final, "final_xyz") - destination)))
                precision = ("unknown" if error is None or result["status"] != "observed" else
                             measure_condition(error, uncertainty, tolerance))
                result.update(source, destination_xyz_m=destination, uncertainty_m=uncertainty,
                              tolerance_m=tolerance, tcp_error_m=error, precision_status=precision)
        self.phases.event("landmark_action", **result)
        return result

    def handoff(self):
        revision = self.robo._ledger.stateful_calls()
        return [
            {**deepcopy(outcome), "current_for_action_revision":
             outcome["sources"][-1]["action_revision"] == revision}
            for outcome in self.outcomes
        ]

    @staticmethod
    def arm_states(before, after, arm):
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        return before["state"][arm], after["state"][arm]

    def verify_lift(self, before_id, after_id, *, arm, min_lift_m,
                    max_slip_m=.020, max_grasp_distance_m=.10):
        """Check observed lift and whether the selected feature moved with the gripper."""
        min_lift_m = positive(min_lift_m, "min_lift_m")
        max_slip_m = positive(max_slip_m, "max_slip_m")
        max_grasp_distance_m = positive(max_grasp_distance_m, "max_grasp_distance_m")
        before, after = self.pair(before_id, after_id)
        hand0, hand1 = self.arm_states(before, after, arm)
        samples = (before, after)
        try:
            p0, u0 = position(before, "target")
            p1, u1 = position(after, "target")
        except LookupError as exc:
            return self.publish("lift", samples, {}, {"arm": arm}, reason=str(exc))
        lift = float(p1[2] - p0[2])
        local0 = rot_from_quat(hand0["eef_quat"]).T @ (p0 - hand0["tcp_pos"])
        local1 = rot_from_quat(hand1["eef_quat"]).T @ (p1 - hand1["tcp_pos"])
        slip = float(np.linalg.norm(local1 - local0))
        hand_travel = float(np.linalg.norm(np.asarray(hand1["tcp_pos"]) - hand0["tcp_pos"]))
        lift_uncertainty = float(u0[2] + u1[2])
        slip_uncertainty = float(np.linalg.norm(u0) + np.linalg.norm(u1))
        values = {"arm": arm, "lift_m": lift, "gripper_relative_motion_m": slip,
                  "gripper_travel_m": hand_travel,
                  "lift_uncertainty_m": lift_uncertainty,
                  "relative_motion_uncertainty_m": slip_uncertainty,
                  "min_lift_m": min_lift_m, "max_slip_m": max_slip_m}
        checks = {
            "target_height": measure_condition(lift, lift_uncertainty, min_lift_m, minimum=True),
            "moves_with_gripper": measure_condition(slip, slip_uncertainty, max_slip_m),
        }
        if (hand_travel < .02 or max(hand0["gripper"], hand1["gripper"]) >= .9
                or np.linalg.norm(local0) + np.linalg.norm(u0) > max_grasp_distance_m):
            checks["moves_with_gripper"] = "unknown"
        return self.publish("lift", samples, checks, values)

    def verify_placement(self, released_id, retreated_id, *, arm,
                         max_contact_gap_m=.015, max_drift_m=.015, min_retreat_m=.05):
        """Check retention at a specified horizontal support after finger withdrawal."""
        max_contact_gap_m = positive(max_contact_gap_m, "max_contact_gap_m")
        max_drift_m = positive(max_drift_m, "max_drift_m")
        min_retreat_m = positive(min_retreat_m, "min_retreat_m")
        released, retreated = self.pair(released_id, retreated_id)
        hand0, hand1 = self.arm_states(released, retreated, arm)
        samples = (released, retreated)
        try:
            p0, u0 = position(released, "contact")
            p1, u1 = position(retreated, "contact")
            support, us = position(retreated, "support")
        except LookupError as exc:
            return self.publish("placement", samples, {}, {"arm": arm}, reason=str(exc))
        separation0 = np.linalg.norm(p0 - hand0["tcp_pos"])
        separation1 = np.linalg.norm(p0 - hand1["tcp_pos"])
        retreat = float(separation1 - separation0)
        gap = float(np.linalg.norm(p1 - support))
        drift = float(np.linalg.norm(p1 - p0))
        gap_uncertainty = float(np.linalg.norm(u1 + us))
        drift_uncertainty = float(np.linalg.norm(u0 + u1))
        values = {"arm": arm, "contact_gap_m": gap, "object_drift_m": drift,
                  "contact_gap_uncertainty_m": gap_uncertainty,
                  "object_drift_uncertainty_m": drift_uncertainty,
                  "withdrawal_m": retreat, "max_contact_gap_m": max_contact_gap_m,
                  "max_drift_m": max_drift_m, "min_retreat_m": min_retreat_m}
        if min(hand0["gripper"], hand1["gripper"]) < .9:
            return self.publish("placement", samples, {}, values, reason="open gripper not observed twice")
        checks = {
            "near_selected_support": measure_condition(gap, gap_uncertainty, max_contact_gap_m),
            "stable_after_release": measure_condition(drift, drift_uncertainty, max_drift_m),
            "gripper_withdrawn": measure_condition(
                retreat, 2 * np.linalg.norm(u0), min_retreat_m, minimum=True),
        }
        if checks["gripper_withdrawn"] == "contradicted":
            checks["gripper_withdrawn"] = "unknown"
        return self.publish("placement", samples, checks, values)

    def verify_insert(self, sample_id, *, max_lateral_m, min_depth_m, max_tilt_deg):
        """Check upright tip-to-rim geometry from one synchronized capture."""
        max_lateral_m = positive(max_lateral_m, "max_lateral_m")
        max_tilt_deg = positive(max_tilt_deg, "max_tilt_deg")
        if not finite(min_depth_m) or max_tilt_deg > 90:
            raise ValueError("Require finite min_depth_m and max_tilt_deg at most 90")
        sample = self.current(sample_id)
        try:
            tip, ut = position(sample, "tip")
            rim, ur = position(sample, "rim")
            upper, uu = position(sample, "axis_point")
        except LookupError as exc:
            return self.publish("insert", (sample,), {}, {}, reason=str(exc))
        axis = upper - tip
        length = np.linalg.norm(axis)
        axis_uncertainty = np.linalg.norm(ut + uu)
        delta = rim - tip
        lateral = float(np.linalg.norm(delta[:2]))
        depth = float(delta[2])
        tilt = None if length <= axis_uncertainty else float(np.degrees(
            np.arccos(np.clip(axis[2] / length, -1., 1.))))
        lateral_uncertainty = float(np.linalg.norm((ut + ur)[:2]))
        depth_uncertainty = float(ut[2] + ur[2])
        tilt_uncertainty = None if tilt is None else float(np.degrees(
            np.arcsin(axis_uncertainty / length)))
        values = {"lateral_offset_m": lateral, "depth_below_rim_m": depth,
                  "lateral_uncertainty_m": lateral_uncertainty,
                  "depth_uncertainty_m": depth_uncertainty,
                  "axis_tilt_uncertainty_deg": tilt_uncertainty,
                  "axis_tilt_deg": tilt, "max_lateral_m": max_lateral_m,
                  "min_depth_m": min_depth_m, "max_tilt_deg": max_tilt_deg}
        checks = {
            "lateral": measure_condition(lateral, lateral_uncertainty, max_lateral_m),
            "depth": measure_condition(depth, depth_uncertainty, min_depth_m, minimum=True),
            "tilt": ("unknown" if tilt is None else measure_condition(
                tilt, tilt_uncertainty, max_tilt_deg)),
        }
        return self.publish("insert", (sample,), checks, values)


def install(kit):
    from .phase_tools import install as install_phases, supported

    if kit.arm != "cells" or not supported(kit.robo):
        raise ValueError("Outcome verification requires native RGB-only RoboDojo and the cells arm")
    phases = getattr(kit, "observation_phases", None) or install_phases(kit)
    helper = OutcomeVerification(kit, phases)
    for name in ("sample_outcome", "verify_lift", "verify_placement", "verify_insert",
                 "verify_relation", "move_to_landmark", "preview_motion"):
        method = getattr(helper, name)
        kit._globals[name] = method
        setattr(kit.robo, name, method)
    return helper
