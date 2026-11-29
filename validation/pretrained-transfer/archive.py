"""Load synchronized RGB, robot proprioception and the original policy target association."""

import json
from pathlib import Path
import cv2
import numpy as np
from pyrualean.multiview_lift import (
    CAMERAS as CAMERAS,
    matrices as matrices,
    views as views,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/heldout-feedback"
OUT = ROOT / "outputs/pretrained-transfer"


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def robot_joints(folder):
    # Only encoder readings are exported to inference. Object poses and joints stay in scoring.
    return {
        r["step"]: r["joints"]
        for r in records(folder / "bench/native-feedback-truth.jsonl")
    }


def videos(folder):
    return [
        next((folder / "bench/eval_result").rglob(f"*_{cam}_*.mp4")) for cam in CAMERAS
    ]


def frames(files, indices):
    result = []
    for path in files:
        cap = cv2.VideoCapture(str(path))
        seq = []
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, img = cap.read()
            if not ok:
                raise ValueError((path, i))
            seq.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        cap.release()
        result.append(seq)
    return np.asarray(result)


def samples(folder):
    from pycocotools import mask as coco

    events = records(folder / "openvl_visual/events.jsonl")
    calls = records(folder / "calls.jsonl")
    found = {}
    native = 0
    for row in calls:
        if row["stateful"]:
            native += row["env_steps"] or 0
        if row["tool"] == "locate" and (row["summary"] or {}).get("found"):
            key = (
                native,
                row["kwargs"].get("text_prompt"),
                row["kwargs"].get("camera", "cam_head"),
            )
            found.setdefault(key, []).append(row["summary"])
    out = []
    for event in events:
        d = event.get("payload", {})
        src = d.get("source", {})
        data = d.get("data", {})
        if not data.get("num_masks") or src.get("camera") != "cam_head":
            continue
        binds = [a["id"] for a in d.get("artifact_refs", []) if a["kind"] == "binding"]
        if not binds:
            continue
        key = (src["source_step"], data.get("query"), "cam_head")
        if not found.get(key):
            continue
        # Match the recorded source instance, rather than selecting a mask with truth.
        artifact = json.loads(
            (folder / "openvl_visual" / (binds[0] + ".json")).read_text()
        )
        options = []
        for k, rle in enumerate(artifact["pred_masks"]):
            m = coco.decode(
                dict(
                    size=[artifact["orig_img_h"], artifact["orig_img_w"]],
                    counts=rle.encode(),
                )
            ).astype(bool)
            pts = np.column_stack(np.nonzero(m))
            if len(pts) == 0:
                continue
            for j, b in enumerate(found[key]):
                dist = np.linalg.norm(np.median(pts, axis=0) - b["centroid_rc"])
                options.append((dist, k, j, m))
        if not options:
            continue
        dist, k, j, m = min(options, key=lambda v: v[:3])
        if dist > 5:
            continue
        baseline = found[key].pop(j)
        out.append((src["source_step"], data["query"], baseline, m, src["image_id"]))
    return out
