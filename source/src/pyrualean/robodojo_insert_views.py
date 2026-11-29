"""Select a calibrated wrist view of the narrow end of a held tube."""
from itertools import combinations
from math import sin

import numpy as np

from .hosts import robodojo_kinematics as kin, robodojo_sight as sight
from .openvl_geometry import calibrated_view

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
MODES = ("fixed", "preset", "active")


def _view_score(pose, hint, normal, previous, current):
    xyz, pitch, yaw, roll = pose
    rotation = kin.orientation(pitch, yaw, roll)
    flange = np.asarray(xyz) - kin.TCP_OFFSET * rotation[:, 0]
    view = sight.wrist_view([*flange, *kin.quat_wxyz(rotation)])
    row, col, depth = (float(value[0]) for value in view.project(hint[None, :]))
    height, width = view.shape
    margin = min(row, col, height - row, width - col)
    if depth <= 0 or margin < 16:
        return None
    direction = view.pos - hint
    direction /= np.linalg.norm(direction)
    incidence = float(np.dot(normal, direction))
    if incidence <= 0:
        return None
    if previous:
        # Avoid a nearly parallel viewing ray, while still favouring a clear end face.
        diversity = max(float(np.linalg.norm(np.cross(direction, ray))) for ray in previous)
        if diversity < sin(np.deg2rad(2)):
            return None
    else:
        diversity = 1.0
    apparent_size = incidence * min(view.fx, view.fy) / depth
    return apparent_size * diversity / (1 + np.linalg.norm(np.asarray(xyz) - current) / .20)


def measure_held_tip(robo, tube_hint, holder, poses, *, mode="active", max_std_m=.003):
    """Measure one held tip with static RGB and optional extra wrist captures.

    Poses are (TCP XYZ, pitch, yaw, roll), in metres/degrees, for the idle
    arm. If supplied, the first is also the approach and retreat waypoint.
    All supplied paths must keep the stationary holder and scene clear.
    """
    hint = np.asarray(tube_hint, dtype=float)
    if hint.shape != (3,) or not np.isfinite(hint).all():
        raise ValueError("tube_hint must be a finite world XYZ triple")
    if holder not in kin.ARMS or mode not in MODES:
        raise ValueError("Use a left/right holder and fixed, preset or active mode")
    if not np.isfinite(max_std_m) or max_std_m <= 0:
        raise ValueError("max_std_m must be positive and finite")
    poses = list(poses)
    for xyz, *angles in poses:
        if np.shape(xyz) != (3,) or len(angles) != 3 or not np.isfinite([*xyz, *angles]).all():
            raise ValueError("Each viewing pose needs finite XYZ, pitch, yaw and roll")

    idle = "left" if holder == "right" else "right"
    wrist = f"cam_{idle}_wrist"
    holding = robo.state().arm(holder)
    # The nominal tube tip is below local -Z of the grasp. This is a view
    # prior only; triangulation still uses recorded pixels and calibration.
    normal = -kin.rot_from_quat(holding.eef_quat)[:, 2]
    evidence, rays, observations, fits, motions = [], [], [], [], []
    best = None

    def capture(camera):
        nonlocal best
        observation = robo.observe_insert_features(camera, tube_hint=hint.tolist(), holder=holder)
        observations.append(observation)
        pixel = observation["pixels_rc"].get("tube_tip")
        if pixel is None:
            return
        view = calibrated_view(robo.camera_meta(camera))
        ray = -view.rays(*pixel)
        rays.append(ray / np.linalg.norm(ray))
        identifier = observation["observation_id"]
        current_fits = []
        for old in [*combinations(evidence, 1), *combinations(evidence, 2)]:
            try:
                fit = robo.measure_insert_features([*old, identifier])["points"]["tube_tip"]
            except ValueError as exc:
                # The native tool can reject evidence if the holder moved.
                fits.append({"observation_ids": [*old, identifier], "reason": str(exc)})
                continue
            fits.append({**fit, "observation_ids": [*old, identifier]})
            if fit["status"] == "ok":
                current_fits.append(fit)
        if current_fits:
            best = min([*current_fits, *([best] if best else [])], key=lambda fit: max(fit["std_xyz_m"]))
        evidence.append(identifier)

    def move(index, phase):
        xyz, pitch, yaw, roll = poses[index]
        outcome = robo.move_to(list(xyz), arm=idle, pitch=pitch, yaw=yaw, roll=roll, path="auto")
        motions.append({"phase": phase, "pose_index": index, "reached": outcome.reached,
                        "steps": outcome.steps_used, "blocked": outcome.blocked,
                        "ik_error": outcome.ik_error})
        return outcome.reached

    def ready():
        return best is not None and max(best["std_xyz_m"]) <= max_std_m

    for camera in CAMERAS:
        capture(camera)
    moved_to = None
    home_reached = True
    try:
        if poses and mode != "fixed" and (mode == "preset" or not ready()):
            moved_to = 0
            if move(0, "approach"):
                capture(wrist)
                pending = list(range(1, len(poses)))
                while pending and (mode == "preset" or not ready()) and not robo.state().truncated:
                    if mode == "preset":
                        index = pending[0]
                    else:
                        current = robo.state().arm(idle)
                        ranked = []
                        for index in pending:
                            score = _view_score(poses[index], hint, normal, rays, current.tcp_pos)
                            if score is not None:
                                ranked.append((score, index))
                        if not ranked:
                            break
                        _, index = max(ranked)
                    pending.remove(index)
                    moved_to = index
                    if move(index, "capture"):
                        capture(wrist)
    finally:
        if moved_to is not None:
            if moved_to != 0:
                move(0, "retreat")
            outcome = robo.home(arm=idle)
            home_reached = outcome.reached
            motions.append({"phase": "home", "reached": outcome.reached, "steps": outcome.steps_used})
    return {"status": "ok" if ready() and home_reached else "unknown",
            "xyz_m": best["xyz_m"] if ready() and home_reached else None, "best_fit": best,
            "observations": observations, "fits": fits, "motions": motions,
            "home_reached": home_reached, "view_steps": sum(motion["steps"] for motion in motions)}
