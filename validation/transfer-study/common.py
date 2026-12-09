"""Offline, sensor-only evaluation helpers. Labels belong to the scoring stage."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pyrualean.openvl_geometry import calibrated_view
from pyrualean.phase_geometry import triangulate_point

GEOMETRY = dict(min_ray_angle_deg=5., max_reprojection_px=1.5, max_std_m=.006)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def inside(mask, rc):
    points = np.asarray(rc, dtype=float).reshape(-1, 2)
    finite = np.isfinite(points).all(axis=1)
    pixels = np.rint(np.where(np.isfinite(points), points, -1)).astype(int)
    valid = finite & (points >= 0).all(axis=1) & (points < np.array(mask.shape)).all(axis=1)
    valid &= (pixels >= 0).all(axis=1) & (pixels < np.array(mask.shape)).all(axis=1)
    result = np.zeros(len(points), bool)
    result[valid] = mask[tuple(pixels[valid].T)]
    return result


def seeds(mask, anchor=None, limit=64):
    if limit < 1:
        raise ValueError("Seed limit must be positive")
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    rc = np.argwhere(interior)
    if not len(rc):
        return np.empty((0, 2), np.float32)
    if anchor is None:
        distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        anchor = np.unravel_index(distance.argmax(), mask.shape)
    if not inside(mask, [anchor])[0]:
        raise ValueError("Source anchor must be inside the selected mask")
    if limit == 1:
        return np.asarray([anchor], np.float32)
    rc = rc[~np.all(rc == np.asarray(anchor), axis=1)]
    if not len(rc):
        return np.asarray([anchor], np.float32)
    selected = rc[np.linspace(0, len(rc) - 1, min(limit - 1, len(rc))).astype(int)]
    return np.vstack([anchor, selected]).astype(np.float32)


def evaluate_matches(case, packet, rc_a, rc_b, confidence=None, cycle_px=None):
    """Geometric support is not proof of same-instance/same-material identity."""
    a, b = (calibrated_view(c) for c in case["cameras"])
    candidates = packet["masks_b"]
    target_union = candidates.any(axis=0) if len(candidates) else np.zeros(b.shape, bool)
    if confidence is None:
        confidence = [None] * len(rc_a)
    if cycle_px is None:
        cycle_px = [None] * len(rc_a)
    rows = []
    for i, (p, q, conf, cycle) in enumerate(zip(rc_a, rc_b, confidence, cycle_px, strict=True)):
        reason = None
        if not inside(packet["mask_a"], [p])[0]:
            reason = "outside_source_mask"
        elif not np.isfinite(q).all() or (conf is not None and not np.isfinite(conf)) or (cycle is not None and not np.isfinite(cycle)):
            reason = "invalid_match"
        elif conf is not None and conf < .2:
            reason = "weak_match"
        elif cycle is not None and cycle > 1.5:
            reason = "roundtrip_failed"
        elif not inside(target_union, [q])[0]:
            reason = "no_target_candidate_support"
        fit = {"status": "unknown", "reason": reason, "xyz_m": None}
        if reason is None:
            fit = triangulate_point([a, b], [p, q], **GEOMETRY)
            if fit["status"] == "ok" and fit["xyz_m"][2] < case["table_z_m"] - .002:
                fit = {"status": "unknown", "reason": "below_support_plane", "xyz_m": None}
        rows.append({"index": i, "source_rc": np.asarray(p).tolist(),
                     "target_rc": np.asarray(q).tolist() if np.isfinite(q).all() else None,
                     "confidence": float(conf) if conf is not None and np.isfinite(conf) else None,
                     "roundtrip_px": float(cycle) if cycle is not None and np.isfinite(cycle) else None, **fit})
    return rows


def lk_track(video, query_rc):
    """Causal LK baseline with forward/backward rejection; lost points stay lost."""
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in video]
    xy = np.asarray(query_rc[:, ::-1], np.float32).copy()
    tracks = [xy.copy()]
    valid = np.ones(len(xy), bool)
    visible = [valid.copy()]
    for before, after in zip(gray[:-1], gray[1:]):
        nxt, good, err = cv2.calcOpticalFlowPyrLK(before, after, xy[:, None], None,
                                               winSize=(19, 19), maxLevel=3)
        if nxt is None:
            valid[:] = False
        else:
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(after, before, nxt, None,
                                                      winSize=(19, 19), maxLevel=3)
            if back is None:
                valid[:] = False
            else:
                valid &= good.ravel().astype(bool) & reverse.ravel().astype(bool)
                valid &= (err.ravel() <= 20) & (np.linalg.norm(back[:, 0] - xy, axis=1) < 1.5)
                valid &= np.isfinite(nxt[:, 0]).all(axis=1)
            xy = nxt[:, 0]
            valid &= (xy >= 0).all(axis=1) & (xy < np.array(after.shape[::-1])).all(axis=1)
        tracks.append(xy.copy())
        visible.append(valid.copy())
    return np.array(tracks), np.array(visible)


def classify_tracks(xy, visible, rest_xy, carry_xy, *, close_holding, post_holding):
    """Endpoint evidence from the same visible points; abstain on conflicting motion."""
    valid = visible[-1].astype(bool) & np.isfinite(xy[-1]).all(axis=1)
    valid &= np.isfinite(rest_xy).all(axis=1) & np.isfinite(carry_xy).all(axis=1)
    separation = np.linalg.norm(rest_xy - carry_xy, axis=1)
    valid &= separation >= 7
    if valid.sum() < 5:
        return {"status": "unknown", "reason": "insufficient_visible_separated_points"}
    rest = np.linalg.norm(xy[-1][valid] - rest_xy[valid], axis=1)
    carry = np.linalg.norm(xy[-1][valid] - carry_xy[valid], axis=1)
    carry_fraction = float(np.mean((carry < 5) & (carry + 4 < rest)))
    rest_fraction = float(np.mean((rest < 5) & (rest + 4 < carry)))
    status = "unknown"
    if carry_fraction >= .75 and close_holding and post_holding:
        status = "confirmed"
    elif rest_fraction >= .75:
        if close_holding and post_holding:
            status = "wrong_object"
        elif not close_holding and not post_holding:
            status = "empty"
    return {"status": status, "visible_points": int(valid.sum()),
            "carry_fraction": carry_fraction, "rest_fraction": rest_fraction}
