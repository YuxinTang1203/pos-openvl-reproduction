"""Calibrated RGB MapAnything reconstruction. No simulator depth, segmentation or object pose."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from archive import BASE, OUT, frames, videos, robot_joints, views, samples
from pyrualean.hosts.robodojo_kinematics import TABLE_Z


from pyrualean.metric_surface import load_model, reconstruct


def main(args):
    model = load_model(args.weights, args.config, args.dino, args.device)
    for path in sorted(BASE.glob("*-*/*/result.json")):
        folder = path.parent
        if folder.name not in ("old", "new"):
            continue
        dest = OUT / folder.parent.name / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / "geometry.json").exists():
            continue
        joints = robot_joints(folder)
        files = videos(folder)
        groups = defaultdict(list)
        for step, q, baseline, mask, frame_id in samples(folder):
            groups[step].append((q, baseline, mask, frame_id))
        result = []
        for step, items in groups.items():
            rgb = frames(files, [step])[:, 0]
            pc, world, rc, c2w = reconstruct(model, rgb, views(joints[step]))
            for q, baseline, mask, frame_id in items:
                target = mask[rc[:, 0], rc[:, 1]]
                obj = world[target]
                rec = dict(
                    step=step,
                    query=q,
                    frame=frame_id,
                    baseline=baseline.get("center_xyz"),
                    baseline_top=baseline.get("top_z"),
                    pixels=len(obj),
                )
                if len(obj) >= 12:
                    top = float(np.quantile(obj[:, 2], 0.8))
                    center = np.median(obj, 0)
                    center[2] = (TABLE_Z + top) / 2
                    rec.update(center=center.tolist(), top=top)
                    if step == 0:
                        path = dest / (frame_id + ".npz")
                        np.savez_compressed(path, pc=pc, target=target, c2w=c2w)
                        rec["cloud"] = path.name
                result.append(rec)
        (dest / "geometry.json").write_text(json.dumps(result) + "\n")
        print(folder.parent.name, folder.name, len(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dino", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    main(p.parse_args())
