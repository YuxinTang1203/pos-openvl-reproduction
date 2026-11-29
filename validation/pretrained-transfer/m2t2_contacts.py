"""Infer grasp pad midpoints on saved visual clouds. No simulator or score inputs."""

import argparse
import json
from pathlib import Path
from scipy.spatial import cKDTree

import numpy as np
import torch
from omegaconf import OmegaConf
from m2t2.m2t2 import M2T2

from pyrualean.hosts.robodojo_kinematics import TABLE_X, TABLE_Y, TABLE_Z
from table_scale import estimate_scale


def propose(model, cfg, cloud, seed):
    pc, mask, pose = (cloud[k] for k in ("pc", "target", "c2w"))
    scale = estimate_scale(pc, mask, pose)
    if scale is None:
        return None
    xyz = pc @ pose[:3, :3].T * scale + pose[:3, 3]
    bounds = (xyz[:, 2] >= TABLE_Z - 0.02) & (xyz[:, 2] < TABLE_Z + 0.5)
    for i, (lo, hi) in enumerate((TABLE_X, TABLE_Y)):
        bounds &= (xyz[:, i] > lo) & (xyz[:, i] < hi)
    xyz, mask = xyz[bounds], mask[bounds]
    if not mask.any():
        return None
    xyz[:, 2] -= TABLE_Z
    xyz[np.abs(xyz[:, 2]) < cfg.eval.surface_range, 2] = 0
    torch.manual_seed(seed)
    idx = np.random.default_rng(seed).choice(
        len(xyz), cfg.data.num_points, replace=len(xyz) < cfg.data.num_points
    )
    pts = torch.as_tensor(xyz[idx], device="cuda", dtype=torch.float)
    inputs = torch.as_tensor(xyz[idx] - xyz.mean(0), device="cuda", dtype=torch.float)
    zero = torch.zeros(1, 3, device="cuda")
    data = dict(
        inputs=inputs[None],
        points=pts[None],
        object_inputs=torch.rand(1, 1024, 6, device="cuda"),
        task_is_place=zero[:, 0],
        bottom_center=zero,
        ee_pose=torch.eye(4, device="cuda")[None],
    )
    with torch.inference_mode():
        out = model.infer(data, cfg.eval)
    best = None
    for poses, scores, contacts in zip(
        *(out[k][0] for k in ("grasps", "grasp_confidence", "grasp_contacts"))
    ):
        if not len(poses):
            continue
        # Upstream contact points are a subset of the sampled scene points.
        distance = (
            cKDTree(xyz[idx][mask[idx]]).query(contacts.cpu().numpy())[0]
            if mask[idx].any()
            else np.full(len(poses), np.inf)
        )
        valid = np.flatnonzero(distance < 1e-5)
        if len(valid):
            confidence = scores.flatten().cpu().numpy()
            i = valid[np.argmax(confidence[valid])]
            pose = poses[i].cpu().numpy()
            midpoint = pose[:3, 3] + 0.1034 * pose[:3, 2]
            midpoint[2] += TABLE_Z
            if best is None or confidence[i] > best["score"]:
                best = dict(xyz=midpoint.tolist(), score=float(confidence[i]))
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("config", "weights", "manifest", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--runs", type=int, default=5)
    args = p.parse_args()
    cfg = OmegaConf.load(args.config)
    model = M2T2.from_config(cfg.m2t2)
    model.load_state_dict(
        torch.load(args.weights, weights_only=True, map_location="cpu")["model"]
    )
    model.cuda().eval()
    results = {}
    for key, path in json.loads(args.manifest.read_text()).items():
        with np.load(path) as cloud:
            candidates = [
                propose(model, cfg, cloud, 1729 + i) for i in range(args.runs)
            ]
            results[key] = max(
                (x for x in candidates if x), key=lambda x: x["score"], default=None
            )
        print(key, results[key], flush=True)
    args.output.write_text(json.dumps(results, indent=2))
