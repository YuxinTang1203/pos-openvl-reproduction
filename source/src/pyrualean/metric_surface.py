"""Calibrated multiview RGB surface inference in a separate model process."""

import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from .multiview_lift import matrices, views
from .hosts.robodojo_kinematics import TABLE_X, TABLE_Y, TABLE_Z


def load_model(weights, config, dino, device):
    from mapanything.models import MapAnything
    from safetensors.torch import load_file

    conf = json.loads(config.read_text())
    conf["encoder_config"]["torch_hub_pretrained"] = False
    hub = torch.hub.load

    def backbone(repo, model, **kwargs):
        assert repo == "facebookresearch/dinov2"
        kwargs.pop("force_reload", None)
        return hub(str(dino), model, source="local", **kwargs)

    with patch.object(torch.hub, "load", backbone):
        model = MapAnything(**conf)
    state = load_file(str(weights))
    # Safetensors omits duplicate names for shared parameters.
    aliases = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    for names in aliases.values():
        saved = next((state[name] for name in names if name in state), None)
        if saved is not None:
            for name in names:
                state.setdefault(name, saved)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval()


def reconstruct(model, rgb, cameras):
    from mapanything.utils.image import preprocess_inputs

    inputs = []
    for img, cam in zip(rgb, cameras):
        k, c2w = matrices(cam)
        inputs.append(
            dict(
                img=img,
                intrinsics=k,
                camera_poses=c2w,
                is_metric_scale=torch.tensor([True]),
            )
        )
    processed = preprocess_inputs(inputs)
    with torch.inference_mode():
        pred = model.infer(
            processed,
            memory_efficient_inference=True,
            minibatch_size=1,
            use_amp=True,
            amp_dtype="bf16",
            apply_mask=True,
            mask_edges=True,
        )
    z = pred[0]["depth_z"][0, ..., 0].float().cpu().numpy()
    kp = processed[0]["intrinsics"][0].detach().cpu().numpy()
    row, col = np.indices(z.shape)
    rays = np.stack(
        [(col - kp[0, 2]) / kp[0, 0], (row - kp[1, 2]) / kp[1, 1], np.ones_like(z)],
        axis=-1,
    )
    model_pc = (rays * z[..., None]).astype(np.float32)
    k, c2w = matrices(cameras[0])
    world = model_pc @ c2w[:3, :3].T + c2w[:3, 3]
    original_rc = np.rint(
        np.stack(
            [rays[..., 1] * k[1, 1] + k[1, 2], rays[..., 0] * k[0, 0] + k[0, 2]],
            axis=-1,
        )
    ).astype(int)
    valid = (
        (z > 0)
        & np.isfinite(z)
        & (original_rc[..., 0] >= 0)
        & (original_rc[..., 0] < rgb[0].shape[0])
        & (original_rc[..., 1] >= 0)
        & (original_rc[..., 1] < rgb[0].shape[1])
    )
    return model_pc[valid], world[valid], original_rc[valid], c2w


def estimate_scale(pc, target, c2w):
    origin = c2w[:3, 3]
    rays = pc @ c2w[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (TABLE_Z - origin[2]) / rays[:, 2]
        surface = origin[:2] + rays[:, :2] * scale[:, None]
    ok = (~target) & np.isfinite(scale) & (scale > 0)
    for axis, extent in enumerate((TABLE_X, TABLE_Y)):
        ok &= (surface[:, axis] > extent[0]) & (surface[:, axis] < extent[1])
    if not target.any() or not ok.any():
        return None
    footprint = surface[target]
    lo, hi = np.quantile(footprint, [0.1, 0.9], axis=0)
    distance = np.linalg.norm(surface - np.median(footprint, axis=0), axis=1)
    # Estimate on surrounding support pixels outside the object's footprint.
    outside = np.any((surface < lo) | (surface > hi), axis=1)
    ids = np.flatnonzero(ok & outside)
    if not len(ids):
        return None
    radius = max(np.linalg.norm(hi - lo), 0.10)
    local = ids[distance[ids] <= 2 * radius]
    return float(np.median(scale[local if len(local) >= 32 else ids]))


def surface_point(pc, mask, c2w):
    if mask.sum() < 12:
        return None
    scale = estimate_scale(pc, mask, c2w)
    if scale is None:
        return None
    patch = pc[mask] @ c2w[:3, :3].T * scale + c2w[:3, 3]
    return [*np.median(patch[:, :2], axis=0).tolist(), float(np.quantile(patch[:, 2], 0.8))]


if __name__ == "__main__":
    src, dest, models = map(Path, sys.argv[1:4])
    torch.set_num_threads(6)
    model = load_model(
        models / "map-verified.safetensors",
        models / "config.json",
        models / "torch/hub/facebookresearch_dinov2_main",
        "cpu",
    )
    with np.load(src) as packet:
        cams = views({side: packet[side] for side in ("left", "right")})
        order = packet["order"]
        pc, _, rc, c2w = reconstruct(model, packet["rgb"][order], [cams[i] for i in order])
        if "--cloud" in sys.argv[4:]:
            np.savez_compressed(dest,pc=pc,rc=rc,c2w=c2w)
            raise SystemExit(0)
        mask = packet["mask"][rc[:, 0], rc[:, 1]]
        result = surface_point(pc, mask, c2w)
    dest.write_text(json.dumps(result))
