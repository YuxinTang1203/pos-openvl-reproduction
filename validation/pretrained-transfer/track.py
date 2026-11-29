"""Run pretrained MV-TAP through each archived policy receipt, using only frames already observed."""

import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from archive import BASE, OUT, records, frames, videos, robot_joints

from pyrualean.multiview_lift import load_model, predict as predict_frames


def predict(model, files, joints, times, seed, device):
    imgs = frames(files, times)
    rgb = np.asarray(
        [
            [
                cv2.resize(frame, (384, 288), interpolation=cv2.INTER_AREA)
                for frame in seq
            ]
            for seq in imgs
        ]
    )
    return predict_frames(model, rgb, joints, times, seed, device)


def main(args):
    model = load_model(args.repo, args.weights, args.device)
    for folder in sorted(BASE.glob("*-*/*/result.json")):
        folder = folder.parent
        if folder.name not in ("old", "new"):
            continue
        dest = OUT / folder.parent.name / folder.name / "tracks.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            continue
        calls = [c for c in records(folder / "calls.jsonl") if c["stateful"]]
        ends = np.cumsum([0] + [c["env_steps"] or 0 for c in calls])
        events = records(folder / "observation_phases/events.jsonl")
        joints = robot_joints(folder)
        files = videos(folder)
        results = []
        for event in events:
            if event["type"] != "contact_outcome":
                continue
            a, b = event["source_step"], event["after_step"]
            rep = dict(
                source_step=a, after_step=b, arm=event["arm"], kind=event["operation"]
            )
            reports = [
                r
                for r in events
                if r["type"] == "precision_execution"
                and r.get("source_step") == a
                and r["arm"] == event["arm"]
            ]
            seed = None
            if reports:
                r = reports[-1]
                ref = r.get("reference") or {}
                seed = r.get("estimated_contact_xyz_m") or r.get("commanded_xyz_m")
                if seed is not None and ref.get("top_z_m") is not None:
                    seed = [*seed[:2], ref["top_z_m"]]
            elif a < len(calls) and calls[a]["tool"] == "move_pose":
                seed = calls[a]["kwargs"]["xyz"]
            if seed is None:
                results.append({**rep, "reason": "missing visual seed"})
                continue
            start, end = map(int, (ends[a], ends[b]))
            # Include both endpoints. Cap long policy sequences and record the sampling interval.
            times = np.unique(
                np.linspace(start, end, min(32, end - start + 1)).round().astype(int)
            ).tolist()
            if len(times) < 2:
                results.append({**rep, "reason": "no motion frames"})
                continue
            results.append(
                {
                    **rep,
                    "seed": seed,
                    **predict(model, files, joints, times, seed, args.device),
                }
            )
        dest.write_text(json.dumps(results) + "\n")
        print(folder.parent.name, folder.name, len(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    main(p.parse_args())
