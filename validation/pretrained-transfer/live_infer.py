"""Perform the learned part of a live trial on the current sensor packet, with no simulator handle."""

import json
from pathlib import Path
import sys
import numpy as np
import torch
from archive import views
from table_scale import estimate_scale
from grasp import load, predict
from reconstruct import load_model, reconstruct
from pyrualean.hosts.robodojo_kinematics import TABLE_Z


def infer(packet, model, grasp_model=None, ggcnn=None, fit=False):
    joints = {side: packet[side] for side in ("left", "right")}
    source = int(packet["source_camera"]) if "source_camera" in packet else 0
    cameras = views(joints)
    order = [source, *[index for index in range(len(cameras)) if index != source]]
    rgb = packet["rgb"][order]
    pc, world, rc, c2w = reconstruct(model, rgb, [cameras[index] for index in order])
    target = packet["mask"][rc[:, 0], rc[:, 1]]
    obj = world[target]
    result = {"valid": int(target.sum())}
    if len(obj) >= 12:
        top = float(np.quantile(obj[:, 2], 0.8))
        center = np.median(obj, 0)
        center[2] = (TABLE_Z + top) / 2
        result.update(center=center.tolist(), top=top)
        scale = estimate_scale(pc, target, c2w)
        if scale is not None:
            if ggcnn:
                from ggcnn_proposal import propose

                metric = c2w[:3, 3] + (world - c2w[:3, 3]) * scale
                result[ggcnn.name] = propose(
                    metric,
                    target,
                    ggcnn,
                    rgb[0, rc[:, 0], rc[:, 1]] if ggcnn.name == "grconvnet" else None,
                    fit,
                )
                if fit:
                    patch = metric[target]
                    ref = np.r_[
                        np.median(patch[:, :2], axis=0), np.quantile(patch[:, 2], 0.8)
                    ]
                    result["surface_offsets"] = (patch - ref).tolist()
            surface = c2w[:3, 3] + (obj - c2w[:3, 3]) * scale
            calibrated_top = float(np.quantile(surface[:, 2], 0.8))
            calibrated_center = np.median(surface, 0)
            calibrated_center[2] = (TABLE_Z + calibrated_top) / 2
            result["table"] = dict(
                center=calibrated_center.tolist(), top=calibrated_top, scale=scale
            )
        if grasp_model:
            net, conf = grasp_model
            result["poses"] = predict(
                net, conf, pc, target, c2w, next(net.parameters()).device
            )
    return result


if __name__ == "__main__":
    src, dest, models = map(Path, sys.argv[1:4])
    torch.set_num_threads(6)
    device = "cpu"
    model = load_model(
        models / "map-verified.safetensors",
        models / "config.json",
        models / "torch/hub/facebookresearch_dinov2_main",
        device,
    )
    grasp_model = (
        load(models / "contact-inference", device) if sys.argv[4] == "contact" else None
    )
    dest.write_text(
        json.dumps(
            infer(
                np.load(src),
                model,
                grasp_model,
                Path(__file__).resolve().parents[2]
                / "assets/pretrained-transfer"
                / sys.argv[4].removesuffix("_fit")
                if sys.argv[4] in ("ggcnn", "grconvnet", "grconvnet_fit")
                else None,
                sys.argv[4] == "grconvnet_fit",
            )
        )
        + "\n"
    )
