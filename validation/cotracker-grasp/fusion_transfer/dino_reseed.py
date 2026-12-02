"""Use frozen dense DINOv2 features to reseed the same observed material."""
from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np

from .hosts import robodojo_sight as sight, robodojo_tools as tools


@lru_cache(maxsize=1)
def encoder():
    import torch

    assets = Path(os.environ['FUSION_DINO_ASSETS'])
    repo = assets / 'torch/hub/facebookresearch_dinov2_main'
    weights = Path(os.environ['FUSION_DINO_CHECKPOINT'])
    model = torch.hub.load(str(repo), 'dinov2_vitl14', source='local', pretrained=False)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return model.eval()


def features(rgb, points, padding):
    import torch
    import torch.nn.functional as F

    height, width = rgb.shape[:2]
    left, top = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - padding)
    right, bottom = np.minimum([width, height], np.ceil(points.max(axis=0)).astype(int) + padding + 1)
    crop = rgb[top:bottom, left:right]
    if min(crop.shape[:2]) < 14:
        raise ValueError('DINOv2 crop is not visible')
    scale = min(3., 420 / max(crop.shape[:2]))
    resized_width, resized_height = [max(14, round(dim * scale / 14) * 14) for dim in crop.shape[:2][::-1]]
    pixels = cv2.resize(crop, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    with torch.inference_mode():
        value = torch.from_numpy(pixels).float().permute(2, 0, 1)[None] / 255
        mean = value.new_tensor([.485, .456, .406])[None, :, None, None]
        std = value.new_tensor([.229, .224, .225])[None, :, None, None]
        tokens = encoder().forward_features((value - mean) / std)['x_norm_patchtokens'][0]
        descriptors = F.normalize(tokens.float()).cpu().numpy()
    rows, cols = np.mgrid[7:resized_height:14, 7:resized_width:14]
    coords = np.column_stack((left + cols.ravel() * crop.shape[1] / resized_width,
                              top + rows.ravel() * crop.shape[0] / resized_height))
    return coords, descriptors


def predict(source_view, current_view, xy, height):
    world_xy, valid = source_view.on_plane(xy[:, 1], xy[:, 0], height)
    rows, cols, depth = current_view.project(np.c_[world_xy, np.full(len(xy), height)])
    projected = np.c_[cols, rows]
    return projected, valid & (depth > .02) & np.isfinite(projected).all(axis=1)


def match(source, current, prediction, current_xy):
    """Reject nonmutual matches, competing features and inconsistent displacement."""
    scores = source @ current.T
    nearby = np.linalg.norm(prediction[:, None] - current_xy[None, :], axis=2) <= 35.
    scores = np.where(nearby, scores, -np.inf)
    best = scores.argmax(axis=1)
    reverse = scores.argmax(axis=0)
    strongest = scores[np.arange(len(best)), best]
    # Nearby tokens on one patch of material can be duplicates. Enforce the
    # margin against spatially distinct alternatives within the search area.
    distinct = np.linalg.norm(current_xy[best, None] - current_xy[None, :], axis=2) >= 10.
    rival = np.max(np.where(distinct, scores, -np.inf), axis=1)
    keep = (reverse[best] == np.arange(len(best))) & (strongest >= .60) & (strongest > rival + .025)
    displacement = current_xy[best[keep]] - prediction[keep]
    if len(displacement) < 5:
        return None, dict(reason='insufficient_unique_dinov2_matches', matches=len(displacement))
    inliers = np.linalg.norm(displacement - np.median(displacement, axis=0), axis=1) <= 7.
    count = int(inliers.sum())
    if count < 5 or count < .70 * len(displacement):
        return None, dict(reason='inconsistent_dinov2_displacement', inliers=count, matches=len(displacement))
    points = current_xy[best[keep][inliers]]
    return points.astype(np.float32).reshape(-1, 1, 2), dict(reason='dinov2_reseeded', seed_points=count)


def reseed(source, current, target, camera):
    view0, view1 = tools._view(target.camera, source[1]), tools._view(camera, current[1])
    if view0 is None or view1 is None:
        return None, dict(reason='missing_dinov2_camera_pose')
    old, new = source[2][target.camera], current[2][camera]
    mask = cv2.erode(target.mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool)
    rows, cols = np.nonzero(mask)
    material = np.column_stack((cols, rows))
    if len(material) < 20:
        return None, dict(reason='insufficient_source_mask_interior')
    projected, valid = predict(view0, view1, material, target.top_z)
    valid &= (projected >= 0).all(axis=1) & (projected < [new.shape[1], new.shape[0]]).all(axis=1)
    projected = projected[valid]
    if len(projected) < 20:
        return None, dict(reason='dinov2_prediction_out_of_view')
    old_xy, old_features = features(old, material, 24)
    in_mask = mask[old_xy[:, 1].astype(int), old_xy[:, 0].astype(int)]
    expected, valid = predict(view0, view1, old_xy, target.top_z)
    select = in_mask & valid
    if select.sum() < 5:
        return None, dict(reason='insufficient_dinov2_source_tokens')
    new_xy, new_features = features(new, projected, 40)
    robot = sight.robot_pixels(view1, current[1], own=tools._WRISTS.get(camera), scale=1., between=False)
    outside = ~robot[new_xy[:, 1].astype(int), new_xy[:, 0].astype(int)]
    if outside.sum() < 5:
        return None, dict(reason='dinov2_target_region_occluded')
    return match(old_features[select], new_features[outside], expected[select], new_xy[outside])
