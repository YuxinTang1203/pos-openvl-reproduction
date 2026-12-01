"""DINOv2 stereo for the center of an upright RoboDojo cube's top face."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from threading import Lock

import cv2
import numpy as np

from .hosts import robodojo_kinematics as kin
from .phase_geometry import triangulate_point

PATCH = 14
CUBE_SIDES_M = (.030, .035, .040)
CORNERS = np.array(list(product((-1, 1), repeat=3)))
FACE_GRID = np.array(list(product(np.linspace(-.8, .8, 9), repeat=2)))
CENTER_SAMPLES = (np.abs(FACE_GRID) <= .201).all(axis=1)
HEIGHT_OFFSETS_M = np.linspace(-.003, .003, 25)


@dataclass(frozen=True)
class CubeFace:
    rc: tuple[int, int]
    height: float
    half: float
    iou: float


def cube_faces(view, mask):
    """Fit head-view silhouette hypotheses at tabletop and stacked heights."""
    rows, cols = np.nonzero(mask)
    if not 100 <= rows.size <= 800 or not (9 <= np.ptp(rows) <= 34 and 9 <= np.ptp(cols) <= 34):
        return []
    height, width = mask.shape
    top, bottom = max(0, int(rows.min()) - 12), min(height, int(rows.max()) + 13)
    left, right = max(0, int(cols.min()) - 12), min(width, int(cols.max()) + 13)
    selected = mask[top:bottom, left:right]
    cy, cx = np.rint([rows.mean(), cols.mean()]).astype(int)
    cc, rr = np.meshgrid(np.arange(cx - 7, cx + 8), np.arange(cy - 9, cy + 3))
    hypotheses = []
    for side, level in product(CUBE_SIDES_M, (1, 2)):
        plane = kin.TABLE_Z + side * level
        half = side / 2
        xy, valid = view.on_plane(rr, cc, plane)
        valid &= (kin.TABLE_X[0] <= xy[..., 0]) & (xy[..., 0] <= kin.TABLE_X[1])
        valid &= (kin.TABLE_Y[0] <= xy[..., 1]) & (xy[..., 1] <= kin.TABLE_Y[1])
        best = None
        for center, row, col in zip(xy[valid], rr[valid], cc[valid], strict=True):
            if not (0 <= row < height and 0 <= col < width and mask[row, col]):
                continue
            y, x, depth = view.project(np.r_[center, plane - half] + CORNERS * half)
            if np.any(depth <= .02):
                continue
            contour = np.rint(np.column_stack((x - left, y - top))).astype(np.int32)
            hull = cv2.convexHull(contour)
            projected = cv2.fillConvexPoly(np.zeros(selected.shape, np.uint8), hull, 1).astype(bool)
            iou = np.count_nonzero(projected & selected) / np.count_nonzero(projected | selected)
            if best is None or iou > best.iou:
                best = CubeFace((int(row), int(col)), plane, half, float(iou))
        if best is not None and best.iou >= .55:
            hypotheses.append(best)
    return hypotheses


def load_encoder(assets):
    import torch
    from safetensors import SafetensorError, safe_open

    repo = assets / "torch/hub/facebookresearch_dinov2_main"
    with torch.device("meta"):
        encoder = torch.hub.load(str(repo), "dinov2_vitg14", source="local", pretrained=False)
    encoder.blocks = encoder.blocks[:24]
    encoder.norm = torch.nn.Identity()
    prefix = "encoder.model."
    try:
        with safe_open(assets / "map-verified.safetensors", framework="pt") as weights:
            state = {key.removeprefix(prefix): weights.get_tensor(key)
                     for key in weights.keys() if key.startswith(prefix)}
    except SafetensorError as exc:
        raise RuntimeError(f"Could not read the local DINOv2 weights: {exc}") from exc
    loaded = encoder.load_state_dict(state, strict=False, assign=True)
    if set(loaded.missing_keys) != {"mask_token"} or loaded.unexpected_keys:
        raise RuntimeError(f"Unexpected DINOv2 checkpoint keys: {loaded}")
    return encoder.eval()


def encode(encoder, rgb):
    import torch
    import torch.nn.functional as F

    h, w = rgb.shape[:2]
    with torch.inference_mode():
        pixels = torch.from_numpy(np.ascontiguousarray(rgb)).float().div(255).permute(2, 0, 1)[None]
        pixels = F.pad(pixels, (0, -w % PATCH, 0, -h % PATCH), mode="replicate")
        mean = torch.tensor([.485, .456, .406])[None, :, None, None]
        std = torch.tensor([.229, .224, .225])[None, :, None, None]
        tokens = encoder.forward_features((pixels - mean) / std)["x_prenorm"][0, 1:]
        features = F.normalize(tokens)
        rr, cc = np.mgrid[PATCH // 2:pixels.shape[-2]:PATCH, PATCH // 2:pixels.shape[-1]:PATCH]
        rc = np.column_stack((rr.ravel(), cc.ravel()))
        inside = (rc[:, 0] < h) & (rc[:, 1] < w)
        return rc[inside], features[inside]


def coarse_match(source, target, source_view, target_view, seed):
    """Rank target tokens inside a calibrated image-space epipolar band."""
    ray = source_view.rays(*seed)
    if abs(ray[2]) < 1e-8:
        return None
    heights = np.array([kin.TABLE_Z - .005, kin.TABLE_Z + .36])
    depths = np.sort((heights - source_view.pos[2]) / ray[2])
    depths[0] = max(depths[0], .02)
    slope = -ray @ target_view.rot[:, 2]
    start_depth = target_view.project(source_view.pos)[2]
    if abs(slope) > 1e-8:
        clipping = (.02 - start_depth) / slope
        if slope > 0:
            depths[0] = max(depths[0], clipping)
        else:
            depths[1] = min(depths[1], clipping)
    elif start_depth < .02:
        return None
    if depths[0] >= depths[1]:
        return None
    rr, cc, _ = target_view.project(source_view.pos + depths[:, None] * ray)
    start, end = np.column_stack((rr, cc))
    line = end - start
    source_rc, source_features = source
    target_rc, target_features = target
    offsets = target_rc - start
    along = np.clip(offsets @ line / max(line @ line, 1e-12), 0, 1)
    inside = np.linalg.norm(offsets - along[:, None] * line, axis=1) <= 10
    if not inside.any():
        return None
    index = np.linalg.norm(source_rc - seed, axis=1).argmin()
    scores = target_features[inside] @ source_features[index]
    return target_rc[inside][int(scores.argmax())]


def sample_face(view, lab, face):
    rows, cols, depth = view.project(face)
    h, w = lab.shape[:2]
    valid = (depth > .02) & (rows >= 0) & (rows < h - 1) & (cols >= 0) & (cols < w - 1)
    values = cv2.remap(lab, cols.astype(np.float32), rows.astype(np.float32), cv2.INTER_LINEAR)
    return values, valid


def unknown(reason, **diagnostics):
    return {"status": "unknown", "reason": reason, "xyz_m": None, **diagnostics}


def refine_cube_top(views, images, seed, coarse, hypotheses):
    """Warp horizontal face patches along the ray and check the winning center."""
    if coarse is None:
        return unknown("no_dinov2_match")
    src, dst = views
    ray = src.rays(*seed)
    if abs(ray[2]) < 1e-8:
        return unknown("source_ray_parallel_to_top")
    src_lab, dst_lab = (
        cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2Lab) for image in images
    )
    best = None
    for hypothesis in hypotheses:
        heights = hypothesis.height + HEIGHT_OFFSETS_M
        source_depth = (heights - src.pos[2]) / ray[2]
        centers = src.pos + source_depth[:, None] * ray
        rows, cols, depth = dst.project(centers)
        pixels = np.column_stack((rows, cols))
        distance = np.linalg.norm(pixels - coarse, axis=1)
        h, w = dst.shape
        inside = (source_depth > .02) & (depth > .02) & (distance <= 4 * PATCH)
        inside &= (heights < dst.pos[2]) & (heights < src.pos[2])
        inside &= (rows >= 0) & (rows < h - 1) & (cols >= 0) & (cols < w - 1)
        if not inside.any():
            continue

        offsets = np.column_stack((hypothesis.half * FACE_GRID, np.zeros(len(FACE_GRID))))
        face = centers[inside, None, :] + offsets
        source, source_in = sample_face(src, src_lab, face)
        target, target_in = sample_face(dst, dst_lab, face)
        valid = source_in & target_in
        delta = source - target
        light, chroma = np.abs(delta[..., 0]), np.linalg.norm(delta[..., 1:], axis=-1)
        cost = np.where(valid, np.minimum(.5 * light + chroma, 45), 45).mean(axis=1)
        cost += 650 * np.abs(HEIGHT_OFFSETS_M[inside]) + .06 * distance[inside]
        idx = int(cost.argmin())
        if best is None or cost[idx] < best[0]:
            agreement = valid[idx] & (light[idx] <= 24) & (chroma[idx] <= 20)
            best = (float(cost[idx]), pixels[inside][idx], agreement)

    if best is None:
        return unknown("no_epipolar_candidate")
    cost, pixel, agreement = best
    top_support = float(agreement.mean())
    center_support = float(agreement[CENTER_SAMPLES].mean())
    diagnostics = dict(
        source_rc=list(seed), wrist_rc=pixel.tolist(), coarse_rc=coarse.tolist(),
        epipolar_cost=cost, face_support=top_support, center_support=center_support,
    )
    if top_support < .50 or center_support < 2 / 3:
        return unknown("top_center_unverified", **diagnostics)
    return {**triangulate_point(views, (seed, pixel)), **diagnostics}


class Dinov2CubeLocator:
    def __init__(self, assets):
        self.assets = assets
        self.encoder = None
        self.frames = OrderedDict()
        self.lock = Lock()

    def frame_features(self, rgb):
        rgb = np.ascontiguousarray(rgb)
        key = (rgb.shape, sha256(rgb).digest())
        with self.lock:
            if key not in self.frames:
                if self.encoder is None:
                    self.encoder = load_encoder(self.assets)
                self.frames[key] = encode(self.encoder, rgb)
            self.frames.move_to_end(key)
            if len(self.frames) > 3:
                self.frames.popitem(last=False)
            return self.frames[key]

    def locate(self, views, images, mask):
        hypotheses = cube_faces(views[0], mask)
        if not hypotheses:
            return unknown("cube_top_not_grounded")
        seed = max(hypotheses, key=lambda face: face.iou).rc
        head, wrist = (self.frame_features(image) for image in images)
        coarse = coarse_match(head, wrist, *views, seed)
        return refine_cube_top(views, images, seed, coarse, hypotheses)
