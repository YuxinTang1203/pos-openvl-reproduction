"""Run perception on archived issued approaches, then score independently."""

import json
from pathlib import Path
import numpy as np
from archive import BASE, OUT, frames, records, robot_joints, videos, views
from pyrualean.contact_face import measure
from pyrualean.hosts import robodojo_sight as sight

DEST = OUT.parent / "contact-localization-ab"


def exclusions(cams, joints):
    state = {f"{side}_arm_joint_state": q for side, q in joints.items()}
    return [
        sight.robot_pixels(v, state, own=arm, scale=1.0, between=False)
        for v, arm in zip(cams, (None, "left", "right"))
    ]


def extract():
    rows = []
    for folder in sorted(BASE.glob("*/new")):
        if not (folder / "calls.jsonl").exists():
            continue
        calls = [c for c in records(folder / "calls.jsonl") if c["stateful"]]
        native = np.r_[0, np.cumsum([c["env_steps"] or 0 for c in calls])]
        joints = robot_joints(folder)
        files = videos(folder)
        for e in records(folder / "observation_phases/events.jsonl"):
            ref = e.get("reference")
            if e["type"] != "precision_execution" or not ref or not e.get("after_step"):
                continue
            step, end = e["source_step"], e["after_step"]
            t = int(native[step])
            rgb = frames(files, [t])[:, 0]
            cams = views(joints[t])
            exclude = exclusions(cams, joints[t])
            surface = np.r_[ref["xyz_m"][:2], ref["top_z_m"]]
            face = measure(rgb, cams, surface, exclude)
            rows.append(
                dict(
                    scene=folder.parent.name,
                    source=step,
                    end=end,
                    native=t,
                    arm=e["arm"],
                    query=ref["target"],
                    operation=e.get("operation"),
                    surface=surface.tolist(),
                    current=e.get("estimated_contact_xyz_m"),
                    command=e["commanded_xyz_m"],
                    face=None if face is None else face.tolist(),
                )
            )
    return rows


if __name__ == "__main__":
    (DEST / "action-predictions.json").write_text(json.dumps(extract(), indent=2))
