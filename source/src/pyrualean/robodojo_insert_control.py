"""Verify and correct a held tube at the final RGB approach to a RoboDojo rack."""
from __future__ import annotations

import numpy as np

from .hosts import robodojo_kinematics as kin
from .robodojo_insert_alignment import upright_rotation

HOVER_CLEARANCE_M = .020
ALIGN_TOLERANCE_M = .0035
TILT_TOLERANCE_DEG = 5.
MAX_CORRECTION_M = .028
FIRST_DESCENT_SLIP_LIMIT_M = .005
FIRST_DESCENT_AXIS_LIMIT_DEG = 5.


def correction_pose(holder, state, slot, offset, axis, tilt, clearance):
    """Choose a reachable straight-line correction that stays clear of the rim."""
    rotation = kin.rot_from_quat(state.eef_quat)
    tcp = np.asarray(state.tcp_pos)
    turning = tilt > TILT_TOLERANCE_DEG
    if turning:
        clearances = [max(.040, clearance), max(.068, clearance), max(.095, clearance)]
        turns = (25., 16., 9.)
        twists = (0., 35., 70., -35., -70.)
    else:
        clearances, turns, twists = [HOVER_CLEARANCE_M], (0.,), (0.,)
    for turn in turns:
        upright = upright_rotation(axis, rotation, max_degrees=turn)
        for height in clearances:
            for twist in twists:
                # Twisting about vertical preserves the improved tilt and can
                # keep the wrist in its reachable orientation above the rack.
                yaw_rotation = kin.orientation(0., twist, 0.) @ kin.orientation(0., 0., 0.).T
                goal_rotation = yaw_rotation @ upright
                goal = slot + [0., 0., height] - goal_rotation @ offset
                horizontal = goal[:2] - tcp[:2]
                distance = np.linalg.norm(horizontal)
                if distance > MAX_CORRECTION_M:
                    goal[:2] = tcp[:2] + horizontal * (MAX_CORRECTION_M / distance)
                transform = np.eye(4)
                transform[:3, :3] = goal_rotation
                transform[:3, 3] = goal
                waypoints, error = kin.line_path(holder, state.joints, transform)
                if waypoints and error is None:
                    return goal.tolist(), kin.angles(goal_rotation)
    return None


def align_above_slot(robo, slot_hint, *, holder, viewing_poses, max_corrections=4,
                     prefer_holder_wrist=False, verify_first_descent=False, verify_cap_slip=False):
    """Reacquire geometry after each bounded correction and finish with the idle arm clear."""
    hint = np.asarray(slot_hint, dtype=float)
    poses = list(viewing_poses)
    if holder not in kin.ARMS or hint.shape != (3,) or not np.isfinite(hint).all():
        raise ValueError("Use a left/right holder and a finite slot XYZ triple")
    if not 2 <= len(poses) <= 3 or any(
        len(pose) != 4 or np.shape(pose[0]) != (3,) or not np.isfinite([*pose[0], *pose[1:]]).all()
        for pose in poses
    ):
        raise ValueError("Provide two or three finite idle-wrist poses")
    if type(max_corrections) is not int or not 0 <= max_corrections <= 4:
        raise ValueError("max_corrections must be an integer from zero to four")

    idle = "left" if holder == "right" else "right"
    wrist = f"cam_{idle}_wrist"
    holder_wrist = f"cam_{holder}_wrist"
    camera_order = (holder_wrist, "cam_head") if prefer_holder_wrist else ("cam_head", holder_wrist)
    scans, motions = [], []
    viewing_index = None
    slot = None
    status = "measurement_unavailable"
    final = None
    held_tube = None
    previous_offset = None
    first_descent = None
    cap_checks = []

    def move_camera(index):
        nonlocal viewing_index
        xyz, pitch, yaw, roll = poses[index]
        outcome = robo.move_to(list(xyz), arm=idle, pitch=pitch, yaw=yaw, roll=roll)
        viewing_index = index
        motions.append({"arm": idle, "view": index, "reached": outcome.reached,
                        "blocked": outcome.blocked, "ik_error": outcome.ik_error})
        return outcome.reached

    def capture(camera, tube_hint, rack):
        return robo.observe_insert_features(
            camera, tube_hint=tube_hint, holder=holder if tube_hint is not None else None,
            slot_hint=rack, alignment=True
        )

    def measure(samples):
        try:
            return robo.measure_insert_features([sample["observation_id"] for sample in samples])["points"]
        except ValueError as exc:
            scans[-1]["fit_error"] = str(exc)
            return {}

    def descent_snapshot(scan, when, cameras=None):
        state = robo.state().arm(holder)
        frame = kin.rot_from_quat(state.eef_quat)
        nominal = (np.asarray(state.tcp_pos) - .059 * frame[:, 2]).tolist()
        pairs = ((wrist, holder_wrist), (wrist, "cam_head"), (holder_wrist, "cam_head"))
        observations = {}
        for pair in (cameras,) if cameras is not None else pairs:
            for camera in pair:
                if camera not in observations:
                    observations[camera] = capture(camera, nominal, None)
            fit = measure([observations[camera] for camera in pair]).get("tube_tip")
            if fit and fit["status"] == "ok":
                offset = frame.T @ (np.asarray(fit["xyz_m"]) - state.tcp_pos)
                axis = frame.T @ np.asarray(fit["axis_xyz"])
                snapshot = {"cameras": pair, "observations": list(observations.values()), "fit": fit,
                            "tip_local_m": offset.tolist(), "axis_local": axis.tolist()}
                scan[when] = snapshot
                return snapshot
        scan[when] = {"observations": list(observations.values()), "status": "measurement_unavailable"}
        return None

    try:
        for iteration in range(max_corrections + 1):
            state = robo.state().arm(holder)
            nominal = (np.array(state.tcp_pos) - .059 * kin.rot_from_quat(state.eef_quat)[:, 2]).tolist()
            scan = {"iteration": iteration, "observations": [], "tube_fits": []}
            scans.append(scan)
            rack_hint = hint.tolist() if slot is None else None
            views = []
            fits = []
            for index in range(len(poses)):
                if not move_camera(index):
                    break
                obs = capture(wrist, nominal, rack_hint)
                scan["observations"].append(obs)
                views.append(obs)
                if "tube_tip" in obs["alignment_visible"]:
                    # A loose tube can rotate even while both images show the
                    # same holder pose. Use simultaneous cameras for its axis.
                    fit = None
                    for camera in camera_order:
                        partner = capture(camera, nominal, None)
                        scan["observations"].append(partner)
                        fit = measure([partner, obs]).get("tube_tip")
                        if fit and fit["status"] == "ok":
                            break
                    if fit is not None:
                        scan["tube_fits"].append(fit)
                        if fit["status"] == "ok":
                            fit_state = robo.state().arm(holder)
                            fits.append((fit, fit_state))
                if slot is not None and fits and index >= 1:
                    break
            if slot is None and len(views) >= 2:
                rack_fit = measure(views).get("slot")
                scan["rack_fit"] = rack_fit
                if rack_fit and rack_fit["status"] == "ok":
                    slot = np.array(rack_fit["xyz_m"])
            if slot is None or not fits:
                break
            if not move_camera(0):
                status = "viewing_arm_blocked"
                break
            fit, fit_state = min(fits, key=lambda item: max(item[0]["silhouette_rms_px"]))
            tip, axis = np.array(fit["xyz_m"]), np.array(fit["axis_xyz"])
            tilt = float(np.degrees(np.arccos(np.clip(axis[2], -1, 1))))
            frame = kin.rot_from_quat(fit_state.eef_quat)
            offset = frame.T @ (tip - fit_state.tcp_pos)
            held_tube = {"tip_offset_local_m": offset.tolist(), "axis_local": (frame.T @ axis).tolist(),
                         "tilt_deg": tilt}
            state = robo.state().arm(holder)
            tcp = np.array(state.tcp_pos)
            rotation = kin.rot_from_quat(state.eef_quat)
            tip = tcp + rotation @ offset
            lateral = float(np.linalg.norm((slot - tip)[:2]))
            clearance = float(tip[2] - slot[2])
            scan.update(tube_fit=fit, lateral_error_m=lateral, tilt_deg=tilt, clearance_m=clearance)
            if prefer_holder_wrist and not verify_cap_slip and previous_offset is not None:
                slip = float(np.linalg.norm(offset - previous_offset))
                scan["tip_slip_since_correction_m"] = slip
                if slip > .012:
                    status = "grasp_slipped_during_approach"
                    break

            if lateral <= ALIGN_TOLERANCE_M and tilt <= TILT_TOLERANCE_DEG and .008 <= clearance <= .035:
                status = "ok"
                final = {"offset_local_m": offset.tolist(), "slot_xyz_m": slot.tolist()}
                break
            if iteration == max_corrections:
                status = "alignment_not_verified"
                break
            if clearance < .006:
                status = "insufficient_clearance"
                break

            correction = correction_pose(holder, state, slot, offset, axis, tilt, clearance)
            if correction is None:
                status = "no_reachable_correction"
                break
            target, (pitch, yaw, roll) = correction
            if prefer_holder_wrist:
                # Start correcting at the high scan. Reobserve after each
                # short descent instead of following a stale grasp offset.
                target[2] = max(target[2], float(tcp[2] - .015))
            check_descent = (verify_first_descent and first_descent is None
                             and target[2] < tcp[2] - .001)
            if check_descent:
                first_descent = {"iteration": iteration}
                before = descent_snapshot(first_descent, "before")
                if before is None:
                    first_descent["status"] = status = "first_descent_baseline_unavailable"
                    break
            before_step = robo.state().step if verify_cap_slip else None
            outcome = robo.move_to(target, arm=holder, pitch=pitch, yaw=yaw,
                                   roll=roll, gripper=1, path="line")
            motions.append({"arm": holder, "target_xyz_m": target,
                            "angles_deg": [pitch, yaw, roll], "reached": outcome.reached,
                            "blocked": outcome.blocked, "ik_error": outcome.ik_error})
            if not outcome.reached or outcome.blocked:
                status = "correction_blocked"
                if check_descent:
                    first_descent["status"] = status
                break
            if verify_cap_slip:
                from .robodojo_insert_slip import check_cap_slip

                cap_check = check_cap_slip(robo.image, holder=holder, before_step=before_step,
                                           after_step=robo.state().step)
                cap_checks.append(cap_check)
                if cap_check["status"] == "slipped":
                    status = "cap_slip_confirmed_during_approach"
                    break
            if check_descent:
                after = descent_snapshot(first_descent, "after", before["cameras"])
                if after is None:
                    first_descent["status"] = status = "first_descent_measurement_unavailable"
                    break
                shift = np.subtract(after["tip_local_m"], before["tip_local_m"])
                drift = float(np.linalg.norm(shift))
                turn = float(np.degrees(np.arccos(np.clip(
                    np.dot(after["axis_local"], before["axis_local"]), -1., 1.
                ))))
                slipped = drift > FIRST_DESCENT_SLIP_LIMIT_M or turn > FIRST_DESCENT_AXIS_LIMIT_DEG
                first_descent.update(tip_drift_m=drift, axial_drift_m=float(shift @ before["axis_local"]),
                                     axis_drift_deg=turn, status="slipped" if slipped else "stable")
                if slipped:
                    status = "grasp_slipped_on_first_descent"
                    break
                offset = np.asarray(after["tip_local_m"])
            previous_offset = offset
    finally:
        if viewing_index is not None:
            if viewing_index != 0:
                move_camera(0)
            if not robo.home(arm=idle).reached:
                status, final = "viewing_arm_not_home", None

    if final is not None:
        state = robo.state().arm(holder)
        rotation = kin.rot_from_quat(state.eef_quat)
        final["tip_offset_world_m"] = (rotation @ final["offset_local_m"]).tolist()
        final["angles_deg"] = list(kin.angles(rotation))
    result = {"status": status, "descent": final, "scans": scans, "motions": motions,
              "held_tube": held_tube}
    if verify_first_descent:
        result["first_descent"] = first_descent
    if verify_cap_slip:
        result["cap_slip_checks"] = cap_checks
    return result
