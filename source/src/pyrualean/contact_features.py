"""Calibrated geometry for preselected spatial features and visible opening rims."""
from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .hosts import robodojo_kinematics as kin
from .phase_geometry import triangulate_point


def visible_rims(mask, occluders, hint_rc, *, max_distance_px=65):
    """Return enclosed rims that remain separated from known foreground occluders."""
    binary = np.asarray(mask, dtype=np.uint8)
    ignored = np.asarray(occluders, dtype=bool)
    if binary.ndim != 2 or ignored.shape != binary.shape:
        raise ValueError("Use aligned foreground and occluder masks")
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    candidates = []
    for contour, links in zip(contours, hierarchy[0], strict=True):
        if links[3] < 0 or not 25 <= cv2.contourArea(contour) <= .12 * binary.sum():
            continue
        pixels = contour[:, 0, ::-1]
        center = pixels.mean(axis=0)
        if len(pixels) < 10 or np.linalg.norm(center - hint_rc) > max_distance_px:
            continue
        region = np.zeros_like(binary)
        cv2.drawContours(region, [contour], 0, 1, -1)
        boundary = cv2.dilate(region, np.ones((3, 3), dtype=np.uint8))
        if np.any(boundary.astype(bool) & ignored):
            continue
        candidates.append(pixels)
    return candidates


def visible_rim_arc(rgb, mask, occluders, hint_rc):
    """Return a supported inner curved edge when an aperture contour is interrupted.

    This only proposes edge pixels. It does not certify depth, aperture size or
    orientation; those still require independent calibrated views.
    """
    gray = cv2.cvtColor(np.asarray(rgb)[..., :3], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 45, 110)
    region = cv2.dilate(np.asarray(mask, np.uint8), np.ones((5, 5), np.uint8))
    edges[(region == 0) | np.asarray(occluders, bool)] = 0
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    proposals = []
    for contour in contours:
        if len(contour) < 15:
            continue
        (cx, cy), (a, b), angle = cv2.fitEllipse(contour)
        if not 6 <= min(a, b) <= max(a, b) <= 100 or max(a, b) / min(a, b) > 3:
            continue
        center_error = np.linalg.norm(np.subtract([cy, cx], hint_rc))
        if center_error > min(a, b) * .25:
            continue
        pixels = contour[:, 0].astype(float)
        theta = np.deg2rad(angle)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        local = (pixels - [cx, cy]) @ rotation / [a / 2, b / 2]
        if np.quantile(abs(np.linalg.norm(local, axis=1) - 1), .9) > .15:
            continue
        # An outer silhouette enclosing the entire instance is not an opening.
        if np.pi * a * b / 4 > .15 * np.count_nonzero(mask):
            continue
        angles = np.sort(np.mod(np.arctan2(local[:, 1], local[:, 0]), 2 * np.pi))
        coverage = 2 * np.pi - np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi]))
        if coverage < np.deg2rad(100):
            continue
        proposals.append((center_error, pixels[:, ::-1]))
    if not proposals:
        return None
    proposals.sort(key=lambda p: p[0])
    if len(proposals) > 1 and proposals[1][0] - proposals[0][0] < 2:
        return None
    return proposals[0][1]


def observer_pose(camera_xyz, aim_xyz, optical_roll=0.):
    """Map a calibrated wrist-camera look direction to a TCP pose."""
    from .hosts import robodojo_kinematics as kin, robodojo_sight as sight

    xyz = np.asarray(camera_xyz, dtype=float)
    backward = xyz - aim_xyz
    if np.linalg.norm(backward) < .04:
        return None
    backward /= np.linalg.norm(backward)
    right = np.cross([0., 0., 1.], backward)
    if np.linalg.norm(right) < .05:
        return None
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    cosine, sine = np.cos(np.deg2rad(optical_roll)), np.sin(np.deg2rad(optical_roll))
    camera = np.eye(4)
    camera[:3, :3] = np.column_stack((cosine * right + sine * up, -sine * right + cosine * up, backward))
    camera[:3, 3] = xyz
    flange = camera @ np.linalg.inv(sight.WRIST_MOUNT)
    flange[:3, 3] = kin.tcp(flange)
    return flange


def candidate_mating_poses(hand, opening_xyz, opening_axis, reference_xyz, reference_axis, clearances):
    """Keep a measured held opening centered on a reference axis at given standoffs."""
    rotation = kin.rot_from_quat(hand.eef_quat)
    offset = rotation.T @ np.subtract(opening_xyz, hand.tcp_pos)
    normal, axis = (np.array(vector, dtype=float, copy=True) for vector in (opening_axis, reference_axis))
    if not np.isfinite(np.r_[offset, normal, axis, reference_xyz, clearances]).all():
        raise ValueError("Mating geometry requires finite measurements")
    normal_length, axis_length = np.linalg.norm(normal), np.linalg.norm(axis)
    if min(normal_length, axis_length) < 1e-9:
        raise ValueError("Mating axes must be nonzero")
    normal /= normal_length
    axis /= axis_length
    if normal @ axis < 0:
        normal = -normal
    cross = np.cross(normal, axis)
    sine = np.linalg.norm(cross)
    adjustment = (Rotation.from_rotvec(cross * np.arctan2(sine, normal @ axis) / sine).as_matrix()
                  if sine > 1e-7 else np.eye(3))
    plans = []
    for twist in (0., 25., -25., 50., -50., 90., -90., 180.):
        end = Rotation.from_rotvec(axis * np.deg2rad(twist)).as_matrix() @ adjustment @ rotation
        poses = []
        for clearance in clearances:
            pose = np.eye(4)
            pose[:3, :3] = end
            pose[:3, 3] = reference_xyz + axis * clearance - end @ offset
            poses.append(pose)
        plans.append((kin.rotation_error(end, rotation), poses))
    return [poses for _, poses in sorted(plans, key=lambda option: option[0])]


def line_from_points(views, ends_rc):
    """Measure a directed segment from corresponding endpoint pixels."""
    pixels = np.asarray(ends_rc, dtype=float)
    if pixels.shape != (len(views), 2, 2):
        raise ValueError("Provide ordered endpoint pixels in each view")
    ends = [triangulate_point(views, pixels[:, index], min_ray_angle_deg=8, max_reprojection_px=2.5,
                              max_std_m=.006) for index in (0, 1)]
    if any(end["status"] != "ok" for end in ends):
        return {"status": "unknown", "reason": "endpoint_fit_failed", "observations": ends}
    root, tip = (np.array(end["xyz_m"]) for end in ends)
    vector = tip - root
    length = np.linalg.norm(vector)
    if length < .012:
        return {"status": "unknown", "reason": "axis_too_short", "observations": ends}
    return {"status": "ok", "root_xyz_m": root.tolist(), "tip_xyz_m": tip.tolist(),
            "axis": (vector / length).tolist(), "length_m": float(length), "observations": ends}


def fit_projected_ridge(views, grays, tip_xyz, root_pixel, *, radius_m, length_range=(.022, .075)):
    """Find the bright line supported on both sides by darker pixels across calibrated views."""
    tip = np.asarray(tip_xyz, dtype=float)
    first = views[0]
    ray = first.rays(*root_pixel)
    median_depth = ((tip - first.pos) @ ray) / (ray @ ray)
    candidates = []
    for depth in np.linspace(median_depth - .065, median_depth + .065, 221):
        root = first.pos + depth * ray
        length = np.linalg.norm(tip - root)
        if not length_range[0] <= length <= length_range[1]:
            continue
        points = root + np.linspace(.1, .84, 17)[:, None] * (tip - root)
        scores = []
        for view, gray in zip(views, grays, strict=True):
            row, col, distance = view.project(points)
            if (distance <= 0).any() or min(row.min(), col.min(), view.shape[0] - row.max(),
                                            view.shape[1] - col.max()) < 18:
                continue
            direction = np.array([row[-1] - row[0], col[-1] - col[0]])
            span = np.linalg.norm(direction)
            if span < 8:
                continue
            normal = np.array([direction[1], -direction[0]]) / span

            def sample(offset):
                return cv2.remap(gray, (col + offset * normal[1])[None].astype("f"),
                                 (row + offset * normal[0])[None].astype("f"), cv2.INTER_LINEAR)[0]

            half = np.clip(view.fx * radius_m / np.median(distance), 3, 10)
            contrast = sample(0) - .5 * (sample(1.7 * half) + sample(-1.7 * half))
            scores.append(float(np.mean(contrast)))
        if len(scores) >= 2:
            candidates.append((min(scores), root, (tip - root) / length, scores))
    if not candidates:
        return {"status": "unknown", "reason": "no_joint_projection"}
    score, root, axis, support = max(candidates, key=lambda candidate: candidate[0])
    rival = max((candidate[0] for candidate in candidates if np.dot(axis, candidate[2]) < .98), default=0.)
    if score < 15 or score - rival < 5:
        return {"status": "unknown", "reason": "ambiguous_ridge", "score": score, "rival": rival}
    return {"status": "ok", "root_xyz_m": root.tolist(), "tip_xyz_m": tip.tolist(),
            "axis": axis.tolist(), "support": support}


def fit_opening(views, rims_rc, center_hint, *, radius_range=(.007, .045), residual_limit=.0025):
    """Fit a planar opening in 3-D using calibrated rays through two or more rims."""
    if len(views) != len(rims_rc) or len(views) < 2:
        raise ValueError("Provide at least two calibrated opening rims")
    hint = np.asarray(center_hint, dtype=float)
    low, high = radius_range
    sets = [np.asarray(rim, dtype=float) for rim in rims_rc]
    unknown = {"status": "unknown"}
    if (hint.shape != (3,) or not np.isfinite(hint).all() or not 0 < low < high
            or any(rim.ndim != 2 or rim.shape[1] != 2 or len(rim) < 8 or not np.isfinite(rim).all()
                   for rim in sets)):
        return {**unknown, "reason": "invalid_rim_observations"}
    directions = np.concatenate([view.rays(*rim.T) for view, rim in zip(views, sets, strict=True)])
    origins = np.concatenate([np.repeat(view.pos[None], len(rim), axis=0)
                              for view, rim in zip(views, sets, strict=True)])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    sight = np.array([view.pos - hint for view in views])
    sight /= np.linalg.norm(sight, axis=1, keepdims=True)
    if max(np.linalg.norm(np.cross(sight[0], earlier)) for earlier in sight[1:]) < .12:
        return {**unknown, "reason": "insufficient_parallax"}

    def normal(params):
        tilt, yaw = params
        return np.array([np.cos(tilt) * np.cos(yaw), np.cos(tilt) * np.sin(yaw), np.sin(tilt)])

    def residual(params):
        center, radii, plane = params[:3], params[3:5], normal(params[5:7])
        denominator = directions @ plane
        safe = np.copysign(np.maximum(np.abs(denominator), .02), denominator)
        distance = ((center - origins) @ plane) / safe
        points = origins + directions * distance[:, None]
        yaw, twist = params[6:]
        tangent = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        tangent = np.cos(twist) * tangent + np.sin(twist) * np.cross(plane, tangent)
        local = (points - center) @ np.column_stack((tangent, np.cross(plane, tangent)))
        radial_error = (np.linalg.norm(local / radii, axis=1) - 1) * min(radii)
        folded = np.where(distance <= 0, .15, 0.)
        return radial_error + folded

    bounds = ([*(hint - .045), low, low, -np.pi / 2, -2 * np.pi, -2 * np.pi],
              [*(hint + .045), high, high, np.pi / 2, 2 * np.pi, 2 * np.pi])
    fits = [least_squares(residual, [*hint, (low + high) / 2, (low + high) / 2, tilt, yaw, 0.], bounds=bounds,
                          loss="soft_l1", f_scale=.0015, max_nfev=120)
            for tilt, yaw in product((-.65, 0., .65), (0., 1., 2.))]
    result = min(fits, key=lambda fit: fit.cost)
    # Partial arcs can fit many different planes/ellipses with equally low residual.
    jac = result.jac / np.maximum(np.linalg.norm(result.jac, axis=0), 1e-12)
    singular = np.linalg.svd(jac, compute_uv=False)
    if singular[-1] < 1e-4 * singular[0]:
        return {**unknown, "reason": "opening_fit_degenerate"}
    residual_mm = float(np.sqrt(np.mean(np.square(result.fun))) * 1000)
    if residual_mm > residual_limit * 1000:
        return {**unknown, "reason": "inconsistent_opening_rims", "residual_mm": residual_mm}
    center, axis = result.x[:3], normal(result.x[5:7])
    radii = np.sort(result.x[3:5])
    if radii[0] <= low + .0005 or radii[1] >= high - .0005 or radii[1] > 3 * radii[0]:
        return {**unknown, "reason": "opening_radius_unconstrained", "residual_mm": residual_mm}
    return {"status": "ok", "center_xyz_m": center.tolist(), "axis": axis.tolist(),
            "radii_m": radii.tolist(), "residual_mm": residual_mm}
