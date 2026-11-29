"""Estimate a held RoboDojo tube from calibrated RGB views of its orange cap."""
from __future__ import annotations

import numpy as np

# Profile measured from the test_tube/00002 visual asset. Axial distances
# start at the narrow end. The cap is rotationally symmetric at image scale.
TUBE_LENGTH_M = .117
CAP_PROFILE = ((.10466, .01753), (.10515, .01753), (.1165, .01753), (TUBE_LENGTH_M, .01753))
CAP_MIDPOINT_M = .111
ANGLES = np.linspace(0, 2 * np.pi, 32, endpoint=False)
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=0)


def cap_support(rgb, view, grasp, candidates, *, cap_masks=False):
    """Return image-space support of a complete orange cap on the held tube."""
    import cv2

    pr, pc, depth = view.project(grasp)
    if depth <= 0:
        raise ValueError("Grasp is behind the camera")
    scale = depth / min(view.fx, view.fy)
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    orange = (red > 135) & (green > 100) & (red - blue > 24) & (red - green > 9)
    choices = []
    for candidate in candidates:
        mask = np.asarray(candidate.mask, dtype=bool)
        if mask.shape != view.shape:
            continue
        support_mask = mask if cap_masks else orange & mask
        count, labels, stats, centres = cv2.connectedComponentsWithStats(support_mask.astype(np.uint8))
        for idx in range(1, count):
            x, y, w, h, area = stats[idx]
            if area < 22 or x < 2 or y < 2 or x + w > view.shape[1] - 2 or y + h > view.shape[0] - 2:
                continue
            centre = centres[idx][::-1]
            distance = float(np.linalg.norm(centre - [pr, pc]) * scale)
            diameter = max(w, h) * scale
            if distance > .11 or not .016 < diameter < .066:
                continue
            component = labels == idx
            if cap_masks and (orange & component).sum() < .25 * area:
                continue
            contours, _ = cv2.findContours(component.astype(np.uint8),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = max(contours, key=cv2.contourArea)[:, 0, ::-1]
            # Small colour caps in the fixed head view can have clipped
            # bands between highlights, even with a dedicated SAM3 mask.
            hull_coverage = .54 if cap_masks and (candidate.score or 0.) >= .3 else .63
            if len(contour) < 5 or area < hull_coverage * cv2.contourArea(cv2.convexHull(contour)):
                continue
            choices.append((float(candidate.score or 0), area, centre, (contour @ DIRECTIONS).max(axis=0)))
    if not choices:
        raise ValueError("Complete orange cap not visible near holder")
    # Duplicate SAM3 masks most often differ at the background or fingers.
    # Prefer the complete colour component when the detections overlap.
    choices.sort(key=lambda item: item[1] * item[0], reverse=True)
    _, area, centre, support = choices[0]
    if any(a > .55 * area and np.linalg.norm(c - centre) * scale > .025
           for _, a, c, _ in choices[1:]):
        raise ValueError("Orange cap association is ambiguous")
    return {"centre_rc": centre.tolist(), "support_px": support.tolist()}


def project_cap(view, center, axis):
    """Project the silhouette support of the nominal cap model."""
    radial_x = np.cross(axis, [1., 0., 0.])
    if np.linalg.norm(radial_x) < 1e-7:
        radial_x = np.cross(axis, [0., 1., 0.])
    radial_x /= np.linalg.norm(radial_x)
    radial_y = np.cross(axis, radial_x)
    circle = (np.cos(ANGLES)[:, None] * radial_x + np.sin(ANGLES)[:, None] * radial_y)
    rim = np.concatenate([
        center + (height - CAP_MIDPOINT_M) * axis + radius * circle
        for height, radius in CAP_PROFILE
    ])
    row, col, depth = view.project(rim)
    if (depth <= 0).any():
        return np.full(len(ANGLES), 1e4)
    return (np.column_stack((row, col)) @ DIRECTIONS).max(axis=0)


def fit_held_tube(views, samples, grasp):
    """Recover the narrow tip and axis from at least two cap silhouettes."""
    from scipy.optimize import least_squares

    unknown = {"status": "unknown", "tip_xyz_m": None, "axis_xyz": None}
    if len(views) < 2:
        return {**unknown, "reason": "cap_needs_two_views"}
    rays = np.array([view.rays(*sample["centre_rc"]) for view, sample in zip(views, samples)])
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    angle = max(float(np.linalg.norm(np.cross(ray, other))) for ray in rays for other in rays)
    if angle < np.sin(np.deg2rad(12)):
        return {**unknown, "reason": "cap_needs_wider_baseline"}
    projectors = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    origins = np.array([view.pos for view in views])
    guess = np.linalg.solve(projectors.sum(axis=0), np.einsum("nij,nj->i", projectors, origins))

    def axis_of(params):
        axis = np.array([*params[3:], 1.])
        return axis / np.linalg.norm(axis)

    def residual(params):
        return np.concatenate([
            project_cap(view, params[:3], axis_of(params)) - sample["support_px"]
            for view, sample in zip(views, samples)
        ])

    direction = guess - grasp
    initial = np.clip(direction[:2] / max(.015, direction[2]), -4, 4)
    fits = [least_squares(residual, [*guess, *seed], loss="soft_l1", f_scale=.8, max_nfev=60)
            for seed in (initial, [0., 0.], -initial)]
    solution = min(fits, key=lambda fit: fit.cost)
    axis = axis_of(solution.x)
    tip = solution.x[:3] - CAP_MIDPOINT_M * axis
    rms = np.sqrt(np.mean(solution.fun.reshape(len(views), -1) ** 2, axis=1))
    if np.max(rms) > 2.0 or np.linalg.norm(tip - grasp) > .13 or np.linalg.norm(solution.x[:3] - grasp) > .12:
        return {**unknown, "reason": "cap_model_inconsistent", "silhouette_rms_px": rms.tolist()}
    return {"status": "ok", "reason": None, "tip_xyz_m": tip.tolist(), "axis_xyz": axis.tolist(),
            "cap_xyz_m": solution.x[:3].tolist(), "silhouette_rms_px": rms.tolist()}


def upright_rotation(axis, rotation, *, max_degrees=25.):
    """Rotate the gripper towards vertical by at most one bounded increment."""
    axis = np.asarray(axis, dtype=float)
    up = np.array([0., 0., 1.])
    cross = np.cross(axis, up)
    sine = np.linalg.norm(cross)
    if sine < 1e-8:
        return rotation
    turn = min(np.arctan2(sine, axis @ up), np.deg2rad(max_degrees))
    x, y, z = cross / sine
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    correction = np.eye(3) + np.sin(turn) * skew + (1 - np.cos(turn)) * (skew @ skew)
    return correction @ rotation


def fit_rack_slot(views, image_rims, hint):
    """Fit the rack lattice to visible matched openings and recover the target."""
    from itertools import combinations

    from .phase_geometry import triangulate_point

    pitch = .036
    unknown = {"status": "unknown", "xyz_m": None}
    observations = []
    for view, rims in zip(views, image_rims):
        rc = np.array(rims, dtype=float).reshape(-1, 2)
        xy, forward = view.on_plane(*rc.T, hint[2])
        observations.append((view, rc[forward], xy[forward]))
    matched = []
    reprojection = []
    for (a, pixels_a, xy_a), (b, pixels_b, xy_b) in combinations(observations, 2):
        if len(xy_a) == 0 or len(xy_b) == 0:
            continue
        gaps = np.linalg.norm(xy_a[:, None] - xy_b, axis=2)
        for i, j in enumerate(gaps.argmin(axis=1)):
            if gaps[i, j] > .014 or gaps[:, j].argmin() != i:
                continue
            fit = triangulate_point([a, b], [pixels_a[i], pixels_b[j]],
                                    max_reprojection_px=2, min_ray_angle_deg=8, max_std_m=.015)
            if fit["status"] != "ok" or abs(fit["xyz_m"][2] - hint[2]) > .018:
                continue
            matched.append(fit["xyz_m"])
            reprojection.append(max(fit["diagnostics"]["reprojection_error_px"]))
    if len(matched) < 2:
        return {**unknown, "reason": "rack_needs_two_matched_openings"}

    xyz = np.array(matched)
    # Some views cannot see the target behind the holder. The previous RGB
    # estimate fixes its cell, while neighbouring openings constrain the pose.
    # The task rack is within 15 degrees of the world axes.
    best = None
    for yaw in np.linspace(-np.deg2rad(18), np.deg2rad(18), 145):
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        grid = np.rint((xyz[:, :2] - hint[:2]) @ rotation / pitch)
        proposals = xyz[:, :2] - pitch * grid @ rotation.T
        target = np.median(proposals, axis=0)
        errors = np.linalg.norm(proposals - target, axis=1)
        inliers = errors < .006
        cells = len(np.unique(grid[inliers], axis=0))
        score = (cells, int(inliers.sum()), -float(np.median(errors)))
        if best is None or score > best[0]:
            best = score, inliers, proposals, np.rad2deg(yaw)
    (cells, _, _), inliers, proposals, yaw_deg = best
    if cells < 2:
        return {**unknown, "reason": "rack_lattice_inconsistent"}
    target = np.r_[np.mean(proposals[inliers], axis=0), np.median(xyz[inliers, 2])]
    if np.linalg.norm(target - hint) > .015:
        return {**unknown, "reason": "rack_target_outside_coarse_cell"}
    return {"status": "ok", "xyz_m": target.tolist(), "reason": None, "matched_cells": cells,
            "max_reprojection_px": float(np.max(np.array(reprojection)[inliers])),
            "yaw_deg": float(yaw_deg)}
