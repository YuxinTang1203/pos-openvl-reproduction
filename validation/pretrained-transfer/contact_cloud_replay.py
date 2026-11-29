"""Produce model inputs and contact predictions from the policy's archived target masks."""

import json
from collections import defaultdict
import numpy as np
import torch
from archive import BASE, OUT, ROOT, frames, robot_joints, samples, videos, views
from reconstruct import load_model, reconstruct
from table_scale import estimate_scale
from pyrualean.hosts.robodojo_kinematics import TABLE_Z

if __name__ == "__main__":
    dest = OUT.parent / "contact-localization-ab"
    cache = dest / "action-clouds"
    cache.mkdir(exist_ok=True)
    models = ROOT / "assets/pretrained-transfer"
    torch.set_num_threads(6)
    model = None
    manifest, result = {}, []
    for folder in sorted(BASE.glob("*/new")):
        if not (folder / "calls.jsonl").exists():
            continue
        scene = folder.parent.name
        groups = defaultdict(list)
        for t, q, prior, mask, frame in samples(folder):
            groups[t].append((q, prior, mask, frame))
        joints = robot_joints(folder)
        for t, items in groups.items():
            rec = None
            for q, prior, mask, frame in items:
                key = scene + "-" + frame
                path = OUT / scene / "new" / (frame + ".npz")
                if not path.exists():
                    path = cache / (key + ".npz")
                if not path.exists():
                    if rec is None:
                        if model is None:
                            model = load_model(
                                models / "map-verified.safetensors",
                                models / "config.json",
                                models / "torch/hub/facebookresearch_dinov2_main",
                                "cpu",
                            )
                        rec = reconstruct(
                            model, frames(videos(folder), [t])[:, 0], views(joints[t])
                        )
                    pc, _, rc, c2w = rec
                    np.savez_compressed(
                        path, pc=pc, c2w=c2w, target=mask[rc[:, 0], rc[:, 1]]
                    )
                with np.load(path) as d:
                    pc, c2w, target = (d[k] for k in ("pc", "c2w", "target"))
                    scale = estimate_scale(pc, target, c2w)
                    table = None
                    if scale is not None and target.sum() >= 12:
                        patch = pc[target] @ c2w[:3, :3].T * scale + c2w[:3, 3]
                        top = np.quantile(patch[:, 2], 0.8)
                        table = [*np.median(patch[:, :2], axis=0).tolist(), float(top)]
                result.append(
                    dict(
                        key=key,
                        scene=scene,
                        native=t,
                        query=q,
                        prior=prior.get("center_xyz"),
                        prior_top=prior.get("top_z"),
                        surface=table,
                    )
                )
                manifest[key] = str(path.resolve())
                print(key, t, flush=True)
                (dest / "all-clouds.json").write_text(json.dumps(manifest, indent=2))
                (dest / "locate-geometry.json").write_text(json.dumps(result, indent=2))
