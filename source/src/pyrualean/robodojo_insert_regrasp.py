"""Recover a loose tube on a clear patch of the RoboDojo tabletop."""
from __future__ import annotations

from itertools import product

import numpy as np

from .hosts import robodojo_kinematics as kin
from .robodojo_insert_alignment import CAP_PROFILE, TUBE_LENGTH_M

# Front-right tabletop, away from the rack and from the other arm.
PADS = ((.29, -.24), (.22, -.30), (.29, -.29), (.17, -.30), (.36, -.28), (.24, -.24))
MIN_RECOVERY_TILT_DEG = 10.
RECOVERABLE = frozenset({"no_reachable_correction", "correction_blocked", "alignment_not_verified"})
TABLE_GRASP_Z = kin.TABLE_Z + .017
CAPWARD_GRASP_M = .028
WRIST_MAX_SHIFT_M = .015
WRIST_MAX_YAW_DEG = 12.
WRIST_BODY_FIT_LIMIT_M = .0015
WRIST_CAP_AGREEMENT_M = .002
LIFT_TILT_LIMIT_DEG = 10.
LIFT_AXIS_DRIFT_LIMIT_DEG = 8.
LIFT_TIP_DRIFT_LIMIT_M = .010
TRANSPORT_STEP_M = .007


def resting_tubes(rgb, view, candidates):
    """Estimate the midpoint and cap direction of each flat tube from RGB."""
    estimates = []
    for candidate in candidates:
        mask = np.asarray(candidate.mask, dtype=bool)
        if mask.shape != view.shape or mask.sum() < 45:
            continue
        if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            continue
        row, col = np.nonzero(mask)
        xy, valid = view.on_plane(row, col, TABLE_GRASP_Z)
        if not valid.all():
            continue
        centre = xy.mean(axis=0)
        _, _, axes = np.linalg.svd(xy - centre, full_matrices=False)
        tangent, across = axes
        longitudinal = (xy - centre) @ tangent
        lateral = (xy - centre) @ across
        limits = np.quantile(longitudinal, [.017, .983])
        length = float(np.diff(limits)[0])
        width = float(np.ptp(np.quantile(lateral, [.025, .975])))
        if not .088 < length < .139 or not .015 < width < .043 or length < 2.5 * width:
            continue
        red, green, blue = rgb[row, col].astype(np.int16).T
        orange = (red > 135) & (green > 90) & (red - blue > 28) & (red - green > 9)
        if orange.sum() < 8:
            continue
        cap_side = float(np.median(longitudinal[orange]))
        if abs(cap_side) < .26 * length:
            continue
        centre += np.mean(limits) * tangent + np.median(lateral) * across
        direction = tangent if cap_side > 0 else -tangent
        # Fit the straight white sidewall separately from the cap and taper.
        signed = longitudinal if cap_side > 0 else -longitudinal
        fraction = .5 + (signed - np.median(signed)) / length
        sections = []
        for boundary in (.20, .30, .40, .50, .60, .70):
            band = (fraction >= boundary) & (fraction < boundary + .09) & ~orange
            if band.sum() >= 8:
                lo, hi = np.quantile(lateral[band], [.12, .88])
                sections.append((np.median(signed[band]), (lo + hi) / 2))
        body_direction = direction
        body_fit_rms = None
        if len(sections) >= 4:
            along, sides = np.asarray(sections).T
            slope, intercept = np.polyfit(along, sides, 1)
            if abs(slope) < .20:
                body_direction = direction + slope * across
                body_direction /= np.linalg.norm(body_direction)
                body_fit_rms = float(np.sqrt(np.mean((sides - (slope * along + intercept))**2)))
        yaw = (np.degrees(np.arctan2(direction[1], direction[0])) + 90.) % 360. - 180.
        if any(np.linalg.norm(np.asarray(item["center_xy_m"]) - centre) < .018 for item in estimates):
            continue
        estimates.append({"center_xy_m": centre.tolist(), "cap_direction_xy": direction.tolist(),
                          "body_direction_xy": body_direction.tolist(),
                          "body_fit_rms_m": body_fit_rms,
                          "cap_center_xy_m": np.median(xy[orange], axis=0).tolist(),
                          "grasp_yaw_deg": float(yaw), "length_m": length, "width_m": width})
    return estimates


def nearby_tube(tubes, pad, *, radius=.075):
    ranked = sorted((np.linalg.norm(np.asarray(tube["center_xy_m"]) - pad), i)
                    for i, tube in enumerate(tubes))
    if not ranked or ranked[0][0] > radius:
        return None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .035:
        return None
    return tubes[ranked[0][1]]


def _waypoints(joints, xyz, rotation):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = xyz
    ways, error = kin.line_path("right", joints, transform)
    return ways if error is None else []


def plan_setdown(state, held, others):
    """Select a collision-checked retreat and a low release on clear table."""
    from scipy.spatial.transform import Rotation

    tcp = np.asarray(state.tcp_pos)
    rotation = kin.rot_from_quat(state.eef_quat)
    axis = np.asarray(held["axis_local"])
    tip = np.asarray(held["tip_offset_local_m"])
    centre = tip + .5 * TUBE_LENGTH_M * axis
    outer_radius = max(radius for _, radius in CAP_PROFILE)
    sweep_radius = max(np.linalg.norm(tip), np.linalg.norm(tip + TUBE_LENGTH_M * axis)) + outer_radius
    lift = tcp.copy()
    lift[2] = max(tcp[2], .973, kin.TABLE_Z + .080 + sweep_radius)
    lifted = _waypoints(state.joints, lift, rotation)
    if not lifted:
        return None
    for pad in PADS:
        if any(np.linalg.norm(np.asarray(item["center_xy_m"]) - pad) < .114 for item in others):
            continue
        for pitch, yaw in product((0., 25., 40., -25.), (0., 25., -25., 50., -50.)):
            direction = kin.orientation(pitch, yaw, 0.)[:, 0]
            half_height = .5 * TUBE_LENGTH_M * abs(direction[2]) + outer_radius * np.linalg.norm(direction[:2])
            release_centre = np.array([*pad, kin.TABLE_Z + .018 + half_height])
            aligned = Rotation.align_vectors([direction], [rotation @ axis])[0].as_matrix() @ rotation
            for twist in (0., 35., -35., 70., -70., 110., -110., 180.):
                release_rot = Rotation.from_rotvec(np.deg2rad(twist) * direction).as_matrix() @ aligned
                release = release_centre - release_rot @ centre
                # Keep the gripper body clear of the table even if the
                # loose tube changes orientation during the retreat.
                release[2] = max(release[2], kin.TABLE_Z + .075)
                high = release.copy()
                high[2] = max(lift[2], release[2] + .11)
                above = _waypoints(lifted[-1], high, release_rot)
                if not above or not _waypoints(above[-1], release, release_rot):
                    continue
                return {"pad_xy_m": pad, "release_axis_xyz": direction.tolist(),
                        "lift": lift.tolist(), "lift_angles": kin.angles(rotation),
                        "above": high.tolist(), "release": release.tolist(),
                        "release_angles": kin.angles(release_rot)}
    return None


def recover_insert_grasp(robo, alignment, slot_hint, viewing_poses, *, max_corrections=4,
                         wrist_refine=False, verify_cap_slip=False):
    """Set the loose tube down, take a new grasp, and run a fresh above-rack scan."""
    result = {"status": "not_applicable", "motions": [], "alignment": None}
    held = alignment.get("held_tube")
    if (alignment.get("status") not in RECOVERABLE or not held
            or held["tilt_deg"] < MIN_RECOVERY_TILT_DEG):
        return result

    def move(xyz, angles, **options):
        return _move(robo, result, xyz, angles, **options)

    def stop(status):
        result["status"] = status
        return result

    if not .07 < robo.state().right.gripper < .8:
        return stop("tube_not_held")
    state = robo.state().right
    other_tubes = robo.find_resting_insert_tubes()
    result["before_setdown"] = {"tcp_xyz_m": list(state.tcp_pos), "quat_wxyz": list(state.eef_quat),
                                "joints": list(state.joints), "table_tubes": other_tubes}
    park = plan_setdown(state, held, other_tubes)
    if park is None:
        return stop("no_clear_setdown")
    result["setdown"] = park
    if not move(park["lift"], park["lift_angles"], gripper=1):
        return stop("retreat_blocked")
    if not move(park["above"], park["release_angles"], gripper=1):
        return stop("setdown_approach_blocked")
    if not move([*park["release"][:2], max(.905, park["release"][2] + .035)],
                park["release_angles"], gripper=1):
        return stop("setdown_approach_blocked")
    if not move(park["release"], park["release_angles"], gripper=1):
        stopped = robo.state().right
        tcp = np.asarray(stopped.tcp_pos)
        # A slipping tube can reach the tabletop before the predicted pose.
        # Back off before opening, only when stopped low over the clear pad.
        if (not result["motions"][-1]["blocked"] or tcp[2] > .865
                or np.linalg.norm(tcp[:2] - park["release"][:2]) > .02
                or not .07 < stopped.gripper < .8):
            return stop("setdown_blocked")
        release = [tcp[0], tcp[1], tcp[2] + .015]
        if not move(release, park["release_angles"], gripper=1):
            return stop("setdown_clearance_blocked")
        result["release_after_backoff_xyz_m"] = release
    if robo.set_gripper("right", -1).opening < .8:
        return stop("release_blocked")
    if not move(park["above"], park["release_angles"], gripper=-1):
        return stop("release_retreat_blocked")

    # A free tube can roll away from the release centre. Keep the wider
    # association restricted to objects not there before we opened.
    candidates = [
        tube for tube in robo.find_resting_insert_tubes()
        if all(np.linalg.norm(np.subtract(tube["center_xy_m"], other["center_xy_m"])) > .035
               for other in other_tubes)
    ]
    tube = nearby_tube(candidates, park["pad_xy_m"], radius=.105)
    if tube is None:
        return stop("released_tube_not_found")
    result["resting_tube"] = tube
    gx, gy = tube["center_xy_m"]
    yaw = tube["grasp_yaw_deg"]
    refined = nearby_tube(robo.find_resting_insert_tubes("cam_right_wrist"), tube["center_xy_m"])
    if refined is None:
        # A vertical grasp can hide the cap in both images. Inspect it at
        # an oblique wrist pitch before entering the final grasp pose.
        if not move([gx, gy, .915], (70., yaw, 0.), gripper=-1, path="auto"):
            return stop("regrasp_approach_blocked")
        refined = nearby_tube(robo.find_resting_insert_tubes("cam_right_wrist"), tube["center_xy_m"])
    if (refined is None or np.linalg.norm(np.subtract(refined["center_xy_m"], tube["center_xy_m"])) > .028
            or np.dot(refined["cap_direction_xy"], tube["cap_direction_xy"]) < .75):
        return stop("released_tube_not_confirmed")
    result["refined_tube"] = refined
    return grasp_and_return(robo, refined, slot_hint, viewing_poses,
                            max_corrections=max_corrections, result=result, wrist_refine=wrist_refine,
                            verify_cap_slip=verify_cap_slip)


def _move(robo, result, xyz, angles, *, gripper=0, path="line"):
    pitch, yaw, roll = angles
    outcome = robo.move_to(list(xyz), arm="right", pitch=pitch, yaw=yaw, roll=roll,
                           gripper=gripper, path=path)
    result["motions"].append({
        "xyz_m": list(xyz), "angles_deg": list(angles), "reached": outcome.reached,
        "blocked": outcome.blocked, "ik_error": outcome.ik_error, "actual_xyz_m": outcome.final_xyz,
    })
    return outcome.reached and not outcome.blocked



def supported_grasp(tube):
    """Place the fingers across the straight body, just below the wider cap."""
    toward_cap = np.asarray(tube.get("body_direction_xy", tube["cap_direction_xy"]), dtype=float)
    point = np.asarray(tube["center_xy_m"]) + CAPWARD_GRASP_M * toward_cap
    yaw = (np.degrees(np.arctan2(toward_cap[1], toward_cap[0])) + 90.) % 360. - 180.
    return point.tolist(), float(yaw)


def wrist_grasp_correction(robo, tube, point, yaw, *, components=False):
    """Estimate a bounded correction from the same tube in fresh wrist RGB."""
    candidates = robo.find_resting_insert_tubes("cam_right_wrist")
    match = nearby_tube(candidates, tube["center_xy_m"], radius=WRIST_MAX_SHIFT_M)
    if match is None:
        return {"status": "tube_not_confirmed"}
    target, heading = supported_grasp(match)
    shift = np.subtract(target, point)
    turn = (heading - yaw + 180.) % 360. - 180.
    measurement = {"xy_m": target, "yaw_deg": heading, "delta_xy_m": shift.tolist(),
                   "delta_yaw_deg": turn}
    if components:
        tangent = np.asarray(tube.get("body_direction_xy", tube["cap_direction_xy"]))
        lateral = np.array([-tangent[1], tangent[0]])
        if tangent @ match["cap_direction_xy"] < .5:
            return {**measurement, "status": "inconsistent_cap_direction"}
        axial_shift = float(shift @ tangent)
        lateral_shift = float(shift @ lateral)
        head_cap, wrist_cap = tube.get("cap_center_xy_m"), match.get("cap_center_xy_m")
        cap_shift = (None if head_cap is None or wrist_cap is None
                     else float(np.subtract(wrist_cap, head_cap) @ tangent))
        body_rms = match.get("body_fit_rms_m")
        body_supported = body_rms is not None and body_rms <= WRIST_BODY_FIT_LIMIT_M
        axial_supported = cap_shift is not None and abs(cap_shift - axial_shift) <= WRIST_CAP_AGREEMENT_M
        decisions = {}
        for name, delta, supported, minimum, maximum in (
            ("lateral", lateral_shift, body_supported, .0005, .008),
            ("axial", axial_shift, axial_supported, .0025, .008),
            ("yaw", turn, body_supported, .5, WRIST_MAX_YAW_DEG),
        ):
            if not supported:
                status = "insufficient_evidence"
            elif abs(delta) > maximum:
                status = "outside_bounds"
            elif abs(delta) < minimum:
                status = "within_deadband"
            else:
                status = "applied"
            decisions[name] = {"delta": delta, "status": status}
        applied_xy = (lateral_shift * lateral * (decisions["lateral"]["status"] == "applied")
                      + axial_shift * tangent * (decisions["axial"]["status"] == "applied"))
        applied_yaw = turn if decisions["yaw"]["status"] == "applied" else 0.
        return {**measurement, "candidate_xy_m": target, "candidate_yaw_deg": heading,
                "xy_m": (point + applied_xy).tolist(), "yaw_deg": (yaw + applied_yaw + 180.) % 360. - 180.,
                "body_fit_rms_m": body_rms, "cap_delta_axial_m": cap_shift, "components": decisions,
                "status": "applied" if any(d["status"] == "applied" for d in decisions.values())
                else "no_supported_correction"}
    if np.linalg.norm(shift) > WRIST_MAX_SHIFT_M or abs(turn) > WRIST_MAX_YAW_DEG:
        return {**measurement, "status": "outside_correction_bounds"}
    return {**measurement, "status": "applied"}


def lift_is_stable(before, after):
    if before is None or after is None:
        return False
    cosine = np.dot(before["axis_local"], after["axis_local"])
    drift = np.linalg.norm(np.subtract(before["tip_local_m"], after["tip_local_m"]))
    return bool(
        max(before["tilt_deg"], after["tilt_deg"]) <= LIFT_TILT_LIMIT_DEG
        and cosine >= np.cos(np.deg2rad(LIFT_AXIS_DRIFT_LIMIT_DEG))
        and drift <= LIFT_TIP_DRIFT_LIMIT_M
    )


def verify_upright_grasp(robo, viewing_poses, result, *, transport_yaw, slot_xy):
    """Check that synchronized RGB fits agree across a small load motion."""
    scans = []
    result["lift_checks"] = scans
    last = None

    def measure():
        state = robo.state().right
        frame = kin.rot_from_quat(state.eef_quat)
        hint = (np.asarray(state.tcp_pos) - .087 * frame[:, 2]).tolist()
        def observe(camera):
            return robo.observe_insert_features(camera, tube_hint=hint, holder="right", alignment=True)

        def fit_pair(a, b):
            ids = [a["observation_id"], b["observation_id"]]
            return robo.measure_insert_features(ids)["points"]["tube_tip"]

        left = observe("cam_left_wrist")
        right = observe("cam_right_wrist")
        samples = [left, right]
        fit = fit_pair(left, right)
        if fit["status"] != "ok":
            head = observe("cam_head")
            samples.append(head)
            fit = fit_pair(left, head)
        scans.append({"observations": samples, "fit": fit})
        if fit["status"] != "ok":
            return None
        axis = np.asarray(fit["axis_xyz"])
        tip_local = frame.T @ (np.asarray(fit["xyz_m"]) - state.tcp_pos)
        value = {"axis_local": (frame.T @ axis).tolist(), "tip_local_m": tip_local.tolist(),
                 "tilt_deg": float(np.degrees(np.arccos(np.clip(axis[2], -1, 1))))}
        scans[-1]["pose"] = value
        return value

    before = after = None
    first_pose = viewing_poses[0]
    try:
        for pose in viewing_poses:
            xyz, pitch, yaw, roll = pose
            view = robo.move_to(list(xyz), arm="left", pitch=pitch, yaw=yaw, roll=roll)
            last = pose
            if view.reached and not view.blocked:
                before = measure()
                if before is not None and before["tilt_deg"] <= LIFT_TILT_LIMIT_DEG:
                    break
        if before is not None and before["tilt_deg"] <= LIFT_TILT_LIMIT_DEG:
            tcp = np.array(robo.state().right.tcp_pos)
            toward_slot = np.asarray(slot_xy) - tcp[:2]
            distance = np.linalg.norm(toward_slot)
            if distance > 0:
                tcp[:2] += toward_slot * (min(distance, .006) / distance)
            tcp[2] += .007
            if _move(robo, result, tcp.tolist(), (0., transport_yaw, 0.), gripper=1):
                after = measure()
    finally:
        if last is not None and last is not first_pose:
            xyz, pitch, yaw, roll = first_pose
            robo.move_to(list(xyz), arm="left", pitch=pitch, yaw=yaw, roll=roll)
        home = robo.home(arm="left")
    opening = robo.state().right.gripper
    result["lift_verified"] = bool(home.reached and .12 < opening < .39 and lift_is_stable(before, after))
    return after if result["lift_verified"] else None


def transport_waypoints(start, end):
    """Ease into and out of lateral motion while keeping the jaw angles fixed."""
    start, end = np.asarray(start), np.asarray(end)
    count = max(1, int(np.ceil(1.5 * np.linalg.norm(end - start) / TRANSPORT_STEP_M)))
    fraction = np.linspace(0., 1., count + 1)[1:]
    eased = fraction**2 * (3. - 2. * fraction)
    return start + eased[:, None] * (end - start)


def grasp_and_return(robo, tube, slot_hint, viewing_poses, *, max_corrections=4,
                     result=None, observer=None, stable=True, wrist_refine=False,
                     verify_cap_slip=False, verify_first_descent=False):
    """Pick up a verified tabletop tube and reacquire alignment above the rack."""
    if result is None:
        result = {"motions": [], "alignment": None}
    viewing_poses = tuple(viewing_poses)
    result["return_checkpoints"] = []

    def move(xyz, angles, **options):
        return _move(robo, result, xyz, angles, **options)

    def stop(status):
        result["status"] = status
        return result

    def checkpoint(stage):
        result["return_checkpoints"].append(stage)
        if observer is not None:
            observer(stage, robo.state().right)

    point, yaw = supported_grasp(tube) if stable else (tube["center_xy_m"], tube["grasp_yaw_deg"])
    gx, gy = point
    if not move([gx, gy, .865], (90., yaw, 0.), gripper=-1, path="auto"):
        return stop("regrasp_pregrasp_blocked")
    if wrist_refine:
        components = wrist_refine == "components"
        correction = wrist_grasp_correction(robo, tube, point, yaw, components=components)
        attempts = [{"view": "pregrasp", **correction}]
        result["wrist_refinement"] = attempts
        oblique = correction["status"] == "tube_not_confirmed"
        if oblique:
            if not move([gx, gy, .915], (70., yaw, 0.), gripper=-1, path="auto"):
                return stop("regrasp_wrist_view_blocked")
            correction = wrist_grasp_correction(robo, tube, point, yaw, components=components)
            attempts.append({"view": "oblique", **correction})
        if correction["status"] == "applied":
            gx, gy = correction["xy_m"]
            yaw = correction["yaw_deg"]
        if oblique or correction["status"] == "applied":
            if not move([gx, gy, .865], (90., yaw, 0.), gripper=-1, path="auto"):
                return stop("regrasp_corrected_pregrasp_blocked")
    result["grasp_plan"] = {"xyz_m": [gx, gy, TABLE_GRASP_Z], "yaw_deg": yaw,
                            "capward_m": CAPWARD_GRASP_M if stable else 0.}
    if not move([gx, gy, TABLE_GRASP_Z], (90., yaw, 0.), gripper=-1):
        return stop("regrasp_blocked")
    if observer is not None:
        checkpoint("pre_close")
    grasp = robo.set_gripper("right", 1)
    result["grasp_opening"] = grasp.opening
    if not grasp.holding or not .12 < grasp.opening < .39:
        return stop("regrasp_not_secure")

    checkpoint("grip_closed")

    # The cap direction fixes which way to rotate the new grasp upright.
    if not move([gx, gy, .875], (90., yaw, 0.), gripper=1):
        return stop("relift_blocked")
    checkpoint("vertical_lift")
    if stable:
        # Finish uprighting on the right of the rack. The verified return
        # then runs across the jaws, limiting pivot around the contact line.
        staging = [slot_hint[0] + .140, slot_hint[1] - .023, .982]
        carry_yaw = float(np.rad2deg(np.arctan2(-.023, .140)))
    else:
        staging, carry_yaw = [.14, -.105, .95], 0.
    for stage, xyz, angles in (
        ("pitch_55", [.19, -.17, .94], (55., yaw, 0.)),
        ("pitch_20", staging, (20., yaw, 0.)),
        ("upright", staging, (0., carry_yaw, 0.)),
    ):
        if not move(xyz, angles, gripper=1, path="auto"):
            return stop("return_blocked")
        checkpoint(stage)
    if stable:
        lift = verify_upright_grasp(robo, viewing_poses, result, transport_yaw=carry_yaw,
                                    slot_xy=slot_hint[:2])
        checkpoint("lift_check")
        if lift is None:
            return stop("lift_not_verified")
        orientation = kin.orientation(0., carry_yaw, 0.)
        offset = orientation @ lift["tip_local_m"]
        target_xy = np.asarray(slot_hint[:2]) - offset[:2]
        rim_from_tcp = float(slot_hint[2] - offset[2])
        start = np.array(robo.state().right.tcp_pos)
        first_height = max(start[2], rim_from_tcp + .068)
        angles = (0., carry_yaw, 0.)
        if first_height > start[2] + .001:
            if not move([*start[:2], first_height], angles, gripper=1):
                return stop("transport_lift_blocked")
            checkpoint("transport_lift")
        start = robo.state().right.tcp_pos
        for index, waypoint in enumerate(transport_waypoints(start, [*target_xy, first_height])):
            if not move(waypoint.tolist(), angles, gripper=1):
                return stop("return_blocked")
            if observer is not None:
                checkpoint(f"carry_{index + 1:02}")
        checkpoint("over_rack")
        heights = stages = ()
    else:
        target_xy = slot_hint[:2]
        heights = (.95, slot_hint[2] + .110, slot_hint[2] + .097, slot_hint[2] + .084)
        stages = ("over_rack", "lower_1", "lower_2", "lower_3")
    for stage, z in zip(stages, heights, strict=True):
        goal = [*target_xy, z]
        approach = transport_waypoints(robo.state().right.tcp_pos, goal).tolist() if stable else [goal]
        for waypoint in approach:
            if not move(waypoint, (0., carry_yaw, 0.), gripper=1, path="line" if stable else "auto"):
                return stop("return_blocked")
        checkpoint(stage)
    if stable:
        from .robodojo_insert_control import align_above_slot

        retry = align_above_slot(robo, slot_hint, holder="right", viewing_poses=viewing_poses,
                                 max_corrections=max_corrections, prefer_holder_wrist=True,
                                 verify_first_descent=(verify_first_descent or wrist_refine == "components")
                                 and not verify_cap_slip,
                                 verify_cap_slip=verify_cap_slip)
    else:
        retry = robo.align_held_insert(slot_hint, holder="right", viewing_poses=viewing_poses,
                                      max_corrections=max_corrections)
    result["alignment"] = retry
    checkpoint("after_rack_scan")
    return stop(retry["status"])
