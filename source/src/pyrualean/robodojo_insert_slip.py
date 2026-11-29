"""Check cap travel in the holder's wrist image and corroborate it from outside."""
from __future__ import annotations

import cv2
import numpy as np

from .robodojo_insert_alignment import CAP_PROFILE

CAP_DIAMETER_MM = 2000 * CAP_PROFILE[0][1]
WRIST_SUSPECT_MM = 5.
EXTERNAL_CONFIRM_MM = 3.


def _cap(rgb, *, holder_view, previous=None):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    # The pale top of the cap separates from the similarly coloured tabletop.
    pale = (red > 210) & (green > 178) & (red - green > 12) & (red - green < 55) & (green - blue > 22)
    height, width = pale.shape
    _, _, stats, centers = cv2.connectedComponentsWithStats(pale.astype(np.uint8))
    candidates = []
    for (x, y, span, rise, area), center in zip(stats[1:], centers[1:]):
        if x <= 1 or y <= 1 or x + span >= width - 1 or y + rise >= height - 1:
            continue
        col, row = center / [width, height]
        if holder_view:
            visible = .17 < span / width < .55 and .04 < rise / height < .36 and .30 < col < .70
        else:
            visible = (.017 < span / width < .09 and .006 < rise / height < .10
                       and .25 < col < .75 and .14 < row < .54)
        if not visible or area < .20 * span * rise:
            continue
        if previous is not None and np.linalg.norm(center - previous) > .065 * width:
            continue
        candidates.append((int(area), center, int(span)))
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[1][0] > .65 * candidates[0][0]):
        return None
    _, center, span = candidates[0]
    return center, span


def _gripper_motion(before, after, cap, cap_width):
    """Fit an image transform from tracked dark gripper features below the cap."""
    first, second = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in (before, after))
    rows, cols = np.ogrid[:first.shape[0], :first.shape[1]]
    nearby = ((np.abs(cols - cap[0]) < 2.2 * cap_width)
              & (rows > cap[1] + .15 * cap_width) & (rows < cap[1] + 2.3 * cap_width))
    dark = cv2.dilate((first < 60).astype(np.uint8), np.ones((5, 5), dtype=np.uint8))
    points = cv2.goodFeaturesToTrack(first, 80, .015, 3, mask=nearby.astype(np.uint8) * dark)
    if points is None or len(points) < 6:
        return None
    tracked, forward, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None, winSize=(15, 15), maxLevel=2)
    if tracked is None:
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(second, first, tracked, None, winSize=(15, 15), maxLevel=2)
    if back is None:
        return None
    valid = ((forward[:, 0] != 0) & (reverse[:, 0] != 0)
             & (np.linalg.norm((back - points)[:, 0], axis=1) < .8))
    if valid.sum() < 6:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(points[valid, 0], tracked[valid, 0],
                                                   method=cv2.RANSAC, ransacReprojThreshold=1.)
    if transform is None or inliers.sum() < max(6, .55 * valid.sum()):
        return None
    inlier_points = points[valid, 0][inliers[:, 0] != 0]
    if (np.ptp(inlier_points, axis=0) < .35 * cap_width).any():
        return None
    return transform, int(inliers.sum())


def _cap_displacement(before, after, *, holder_view):
    if before.shape != after.shape:
        return {"status": "measurement_unavailable"}
    first = _cap(before, holder_view=holder_view)
    second = _cap(after, holder_view=holder_view,
                  previous=first[0] if first is not None and not holder_view else None)
    if first is None or second is None:
        return {"status": "cap_unavailable"}
    start, width_before = first
    end, width_after = second
    if not .6 * width_before <= width_after <= 1.6 * width_before:
        return {"status": "cap_width_changed"}
    expected = start
    evidence = {}
    if not holder_view:
        fit = _gripper_motion(before, after, start, width_before)
        if fit is None:
            return {"status": "gripper_tracking_unavailable"}
        transform, inliers = fit
        expected = transform[:, :2] @ start + transform[:, 2]
        evidence["gripper_track_inliers"] = inliers
    shift = end - expected
    # Cap width provides a local image scale. This is projected travel, not a 3D distance.
    displacement = CAP_DIAMETER_MM * np.linalg.norm(shift) / ((width_before + width_after) / 2)
    return {"status": "ok", "apparent_displacement_mm": float(displacement),
            "cap_before_xy_px": start.tolist(), "cap_after_xy_px": end.tolist(),
            "expected_after_xy_px": expected.tolist(), "residual_xy_px": shift.tolist(),
            "cap_width_px": [width_before, width_after], **evidence}


def check_cap_slip(image, *, holder, before_step, after_step):
    """Read another camera only when the holder wrist sees suspicious motion."""
    wrist = f"cam_{holder}_wrist"
    idle = "left" if holder == "right" else "right"

    def measure(camera, holder_view):
        try:
            before = image(camera, step=before_step)
            after = image(camera, step=after_step)
        except (OSError, ValueError):
            return {"camera": camera, "status": "measurement_unavailable"}
        return {"camera": camera, **_cap_displacement(before, after, holder_view=holder_view)}

    primary = measure(wrist, True)
    result = {"before_step": before_step, "after_step": after_step,
              "primary": primary, "confirmation": []}
    if primary["status"] != "ok":
        return {**result, "status": "measurement_unavailable"}
    if primary["apparent_displacement_mm"] <= WRIST_SUSPECT_MM:
        return {**result, "status": "stable"}
    for camera in ("cam_head", f"cam_{idle}_wrist"):
        measured = measure(camera, False)
        result["confirmation"].append(measured)
        if measured["status"] == "ok":
            slipped = measured["apparent_displacement_mm"] > EXTERNAL_CONFIRM_MM
            return {**result, "status": "slipped" if slipped else "unconfirmed"}
    return {**result, "status": "unconfirmed"}
