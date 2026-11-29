"""Calibrated patch stereo and native locate fallback for visible part pixels."""

import cv2
import numpy as np
from pycocotools.mask import encode

from .hosts import robodojo_tools as tools
from .hosts.robodojo_native import _Primitives
from .mast3r_auto_v36 import digest
from .mast3r_geometry import triangulate


def native_point(scene, sam, instance, part, *, source_camera="cam_head"):
    # Fresh state per query so unrelated locate calls cannot populate the hit cache.
    primitives = _Primitives(scene, sam)
    rgb = scene.get_obs()["vision"][source_camera]["color"]
    mask = sam.segment(rgb, point=instance, min_score=0.0) if instance is not None else None
    if mask is None or not mask.found or not mask.mask[tuple(instance)]:
        return None, "no_instance_mask"
    located = tools.locate_mask(
        primitives,
        camera=source_camera,
        mask_rle=encode(np.asfortranarray(mask.mask, np.uint8)),
        score=float(mask.score),
        source_rgb_sha256=digest(rgb),
        source_step=scene.get_status()["step"],
    )
    if not located.get("found"):
        return None, "locate_failed"
    result = tools.back_project(primitives, *part, camera=source_camera)
    if result.get("surface") != "object":
        return None, result.get("surface", "no_point")
    return np.array(result["world_xyz"]), "object"


def ray_point(metas, source, other):
    g = triangulate(*metas, np.array([source]), np.array([other]))
    return g["xyz_m"][0] if g["accepted"][0] else None


def stereo_point(metas, views, grays, source, other):
    """Search the calibrated epipolar line near the wrist prediction using warped 11x11 patches."""
    a, b = views
    src = np.asarray(source)
    hint = np.asarray(other)
    r, c = src
    radius = 5
    if (
        r < radius
        or c < radius
        or r + radius >= grays[0].shape[0]
        or c + radius >= grays[0].shape[1]
    ):
        return None, "source_border"
    ray = a.rays(*src)
    rr, cc, _ = b.project(a.pos + np.array([1.0, 2.0])[:, None] * ray)
    p = np.array([rr[0], cc[0]])
    direction = np.array([rr[1] - rr[0], cc[1] - cc[0]])
    direction /= np.linalg.norm(direction)
    foot = p + direction * np.dot(hint - p, direction)
    offset = np.linalg.norm(foot - hint)
    if offset > 12:
        return None, "epipolar_gate"
    grid = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    rays = a.rays(r + grid[0], c + grid[1])
    template = grays[0][r - radius : r + radius + 1, c - radius : c + radius + 1].astype(float)
    template -= template.mean()
    if template.std() < 2:
        return None, "low_texture"
    candidates = []
    for delta in np.arange(-12, 12.01, 0.5):
        target = foot + direction * delta
        if np.linalg.norm(target - hint) > 12 or np.any(target < 0) or np.any(target >= b.shape):
            continue
        xyz = ray_point(metas, src, target)
        if xyz is None:
            continue
        _, _, z = a.project(xyz)
        y, x, depth = b.project(a.pos + rays * z)
        if (
            depth.min() <= 0
            or min(x.min(), y.min()) < 0
            or x.max() >= b.shape[1] - 1
            or y.max() >= b.shape[0] - 1
        ):
            continue
        patch = cv2.remap(grays[1], x.astype("f"), y.astype("f"), cv2.INTER_LINEAR).astype(float)
        patch -= patch.mean()
        if patch.std() < 2:
            continue
        corr = np.sum(patch * template) / (np.linalg.norm(patch) * np.linalg.norm(template))
        candidates.append((float(corr), delta, xyz))
    if not candidates:
        return None, "no_stereo_match"
    corr, delta, xyz = max(candidates, key=lambda v: v[0])
    rival = max((s for s, d, _ in candidates if abs(d - delta) >= 3), default=-1)
    if corr < 0.70 or corr - rival < 0.03:
        return None, "weak_or_ambiguous_match"
    return xyz, "accepted"
