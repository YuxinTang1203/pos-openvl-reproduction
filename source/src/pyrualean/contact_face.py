"""Triangulate the interior of the same visible contact face in calibrated RGB views."""

from itertools import combinations

import cv2
import numpy as np


def face_pixel(rgb, view, seed, excluded=None):
    row, col, depth = view.project(seed)
    if depth <= 0:
        return None
    r, c = int(round(float(row))), int(round(float(col)))
    h, w = rgb.shape[:2]
    if not (3 <= r < h - 3 and 3 <= c < w - 3) or (excluded is not None and excluded[r, c]):
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2LAB)
    color = np.median(lab[r - 1 : r + 2, c - 1 : c + 2].reshape(-1, 3), axis=0)
    mask = (np.linalg.norm(lab.astype(np.float32) - color, axis=2) < 30).astype("uint8")
    if excluded is not None:
        mask[excluded] = 0
    if not mask[r, c]:
        return None
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x, y, width, height, area = stats[labels[r, c]]
    if (
        area < 20
        or area > h * w * 0.08
        or min(width, height) < 3
        or x * y == 0
        or x + width >= w
        or y + height >= h
    ):
        return None
    if area < 0.40 * width * height:
        return None
    return centers[labels[r, c]]


def measure(rgb, cameras, seed, exclusions=None):
    visible = []
    for i, (image, view) in enumerate(zip(rgb, cameras)):
        uv = face_pixel(image, view, seed, None if exclusions is None else exclusions[i])
        if uv is not None:
            ray = view.rays(uv[1], uv[0])
            visible.append((view, uv, ray / np.linalg.norm(ray)))
    candidates = []
    for a, b in combinations(visible, 2):
        if np.linalg.norm(np.cross(a[2], b[2])) < 0.18:
            continue
        proj = np.asarray([np.eye(3) - np.outer(ray, ray) for _, _, ray in (a, b)])
        xyz = np.linalg.solve(proj.sum(0), sum(p @ v.pos for p, (v, _, _) in zip(proj, (a, b))))
        if np.linalg.norm(xyz - seed) > 0.025:
            continue
        errors = []
        for v, uv, _ in visible:
            r, c, z = v.project(xyz)
            errors.append(np.linalg.norm(uv - [c, r]) if z > 0 else np.inf)
        support = [e for e in errors if e <= 3]
        if len(support) >= 2:
            candidates.append((-len(support), np.mean(support), xyz))
    if not candidates:
        return None
    return min(candidates, key=lambda x: x[:2])[2]


def face_on_surface(image, view, mask, seed):
    """Locate the face in its selected instance at the supplied surface height."""
    uv = face_pixel(image, view, seed, ~np.asarray(mask, dtype=bool))
    if uv is None:
        return None
    xy, ok = view.on_plane(np.array([uv[1]]), np.array([uv[0]]), float(seed[2]))
    if not ok[0] or np.linalg.norm(xy[0] - seed[:2]) > 0.018:
        return None
    return np.r_[xy[0], seed[2]]


def fused_landing_xy(prior, surface, face):
    """Spatial median of the footprint, reconstructed patch, and visible face estimates."""
    if surface is None or face is None:
        return None
    points = np.asarray([prior[:2], surface[:2], face[:2]], dtype=float)
    if not np.isfinite(points).all():
        return None
    estimate = points.mean(axis=0)
    for _ in range(64):
        distances = np.maximum(np.linalg.norm(points - estimate, axis=1), 1e-6)
        update = np.average(points, axis=0, weights=1 / distances)
        if np.linalg.norm(update - estimate) < 1e-6:
            return update
        estimate = update
    return estimate
