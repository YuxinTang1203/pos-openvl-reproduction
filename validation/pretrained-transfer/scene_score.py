"""Reference landmarks from public benchmark asset geometry, read by scoring only."""

import json
import numpy as np
from pyrualean.hosts import robodojo_kinematics as kin
from archive import BASE, OUT, records

ASSETS = BASE.parents[2] / "RoboDojo/Assets"
STROKE_M = (
    0.01004  # USD prismaticJoint limits -0.00504 m and +0.005 m, both button assets.
)


def landmark_geometry(task, layout, roots=None):
    scene = json.loads(
        (ASSETS / f"Eval_Layout/RoboDojo/arx_x5/0/{task}_{layout}.json").read_text()
    )
    if roots is None:
        roots = records(
            BASE / f"{task}-{layout}" / "new/bench/native-feedback-truth.jsonl"
        )[0]["positions"]
    landmarks = {}
    for kind in ("Rigid", "Articulation"):
        for group, items in scene.get(kind, {}).items():
            for item in items:
                label = item.get("label")
                if label not in roots:
                    continue
                metadata = (
                    ASSETS
                    / f"Object/RoboDojo/{kind}/{group}/{item['category_idx']:05d}/metadata.json"
                )
                meta = json.loads(metadata.read_text())
                rot = kin.rot_from_quat(item["default_ori"])
                vertices = (
                    np.asarray(meta["geometry"]["aligned_bbox"]["vertices"])
                    * item["scale"]
                )
                points = (vertices @ rot.T) + roots[label]
                center = (points.max(0) + points.min(0)) / 2
                landmarks[label] = dict(
                    center=center.tolist(),
                    root=roots[label],
                    top=float(points[:, 2].max()),
                    height=float(np.ptp(points[:, 2])),
                    stroke=STROKE_M if kind == "Articulation" else None,
                )
    assert set(landmarks) == set(roots)
    return landmarks


if __name__ == "__main__":
    for task in ("general_pickup", "stack_blocks", "press_by_number"):
        data = {i: landmark_geometry(task, i) for i in (23, 41)}
        (OUT / f"score-{task}.json").write_text(json.dumps(data, indent=2) + "\n")
