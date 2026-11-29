"""Run the released Contact-GraspNet PyTorch port and convert its finger contacts to X5 TCP."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree
from archive import OUT


def load(repo, device):
    sys.path.insert(0, str(repo))
    from contact_graspnet_pytorch.contact_graspnet import ContactGraspnet
    from numpy.core.multiarray import scalar

    conf = yaml.safe_load(
        (repo / "checkpoints/contact_graspnet/config.yaml").read_text()
    )
    model = ContactGraspnet(conf, torch.device(device))
    with torch.serialization.safe_globals(
        [
            (scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            type(np.dtype("float32")),
            type(np.dtype("float64")),
        ]
    ):
        ckpt = torch.load(
            repo / "checkpoints/contact_graspnet/checkpoints/model.pt",
            map_location="cpu",
            weights_only=True,
        )
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval(), conf


def predict(model, conf, pc, target, c2w, device):
    seg = pc[target]
    if len(seg) < 12:
        return []
    lo, hi = np.quantile(seg, [0.01, 0.99], axis=0)
    size = np.clip(np.max(hi - lo) * 2, 0.2, 0.6)
    local = pc[np.all(np.abs(pc - (lo + hi) / 2) < size / 2, axis=1)]
    if not len(local):
        return []
    num = conf["DATA"]["raw_num_points"]
    rng = np.random.default_rng(1729)
    chosen = local[rng.choice(len(local), num, replace=len(local) < num)] * np.array(
        [-1, -1, 1], np.float32
    )
    mean = chosen.mean(0)
    torch.manual_seed(1729)
    with torch.inference_mode():
        out = model(torch.from_numpy(chosen - mean)[None].to(device))

    def array(k):
        return out[k][0].detach().cpu().numpy()

    scores = array("pred_scores").ravel()
    widths = array("offset_pred").ravel()
    xyz = (array("pred_points") + mean) * [-1, -1, 1]
    distance, _ = cKDTree(seg).query(xyz)
    ids = np.flatnonzero(
        (distance < conf["TEST"]["filter_thres"])
        & (scores >= conf["TEST"]["first_thres"])
    )
    world_rot = c2w[:3, :3] @ np.diag([-1, -1, 1])
    raw = array("pred_grasps_cam")
    result = []
    for i in ids[np.argsort(-scores[ids])]:
        axes = world_rot @ raw[i, :3, :3]
        opening = float(widths[i])
        if opening > 0.1114 or opening <= 0:
            continue
        pt = c2w[:3, :3] @ xyz[i] + c2w[:3, 3]
        tcp = pt + axes[:, 0] * opening / 2
        approach, jaw = axes[:, 2], axes[:, 0]
        rot = np.stack([approach, jaw, np.cross(approach, jaw)], axis=1)
        if any(
            np.linalg.norm(tcp - np.array(r["xyz"])) < 0.005
            and abs(jaw @ np.array(r["rot"])[:, 1]) > 0.96
            and approach @ np.array(r["rot"])[:, 0] > 0.96
            for r in result
        ):
            continue
        result.append(
            dict(
                xyz=tcp.tolist(),
                rot=rot.tolist(),
                width=opening,
                score=float(scores[i]),
            )
        )
        if len(result) == 48:
            break
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    model, config = load(args.repo, args.device)
    for path in sorted(OUT.glob("*-*/*/geometry.json")):
        if path.parents[1].name.startswith("press"):
            continue
        rows = []
        for rec in json.loads(path.read_text()):
            if "cloud" not in rec:
                continue
            d = np.load(path.parent / rec["cloud"])
            poses = predict(model, config, d["pc"], d["target"], d["c2w"], args.device)
            rows.append(dict(query=rec["query"], frame=rec["frame"], poses=poses))
        (path.parent / "grasps.json").write_text(json.dumps(rows) + "\n")
