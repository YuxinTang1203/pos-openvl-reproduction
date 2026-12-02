"""Bind a current segmentation to the existing target before selecting visible points."""
import cv2
import numpy as np
from . import sam3_grasp


def seed_current_target(rgb, masks, expected, robot):
    """No old mask is returned as a current observation; ambiguity abstains."""
    robot = np.asarray(robot, dtype=bool)
    # Robot overlap makes those pixels unknown. It does not invalidate the
    # rest of an independently segmented object. Never seed the excluded pixels.
    clean = [np.asarray(mask, dtype=bool) & ~robot for mask in masks]
    index, status, overlap = sam3_grasp.associate(expected, clean)
    report = dict(association=status, overlap=float(overlap), candidates=len(clean))
    if index is None or overlap < .40:
        return None, {**report, 'reason': 'current_target_not_uniquely_associated'}
    current = np.asarray(clean[index], dtype=bool) & ~robot
    interior = cv2.erode(current.astype(np.uint8), np.ones((5, 5), np.uint8))
    gray = cv2.cvtColor(np.asarray(rgb)[..., :3], cv2.COLOR_RGB2GRAY)
    seeds = cv2.goodFeaturesToTrack(gray, 60, .008, 4, mask=interior)
    count = 0 if seeds is None else len(seeds)
    report.update(mask_pixels=int(current.sum()), interior_pixels=int(interior.sum()), seed_points=count)
    if count < 5:
        return None, {**report, 'reason': 'insufficient_visible_preclose_points'}
    return seeds, {**report, 'reason': 'current_visible_target_seeded'}


def refine_robot_occlusion(geometric, robot_masks):
    """A capsule is a spatial prior, not proof that its finger gap is opaque.

    Require current image robot evidence inside the geometric prior. With no
    such evidence, retain the conservative prior instead of inventing visibility.
    """
    geometric = np.asarray(geometric, dtype=bool)
    masks = [np.asarray(m, dtype=bool) for m in robot_masks]
    if not masks:
        return geometric.copy(), 'geometric_fallback'
    if any(m.shape != geometric.shape for m in masks):
        raise ValueError('Robot masks must use current camera pixels')
    observed = np.logical_or.reduce(masks)
    if not np.any(observed & geometric):
        return geometric.copy(), 'geometric_fallback'
    return observed & geometric, 'current_robot_segmentation'
