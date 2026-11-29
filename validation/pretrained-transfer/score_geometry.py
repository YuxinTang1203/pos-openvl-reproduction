"""Score the three localization estimates on exactly the same precontact packet per scene."""

import json
import numpy as np
from archive import OUT
from score_live import target
from table_scale import estimate_scale
from pyrualean.hosts.robodojo_kinematics import TABLE_Z


def score():
    reports = []
    for key, query in json.loads((OUT / "queries.json").read_text()).items():
        task, layout = key.rsplit("-", 1)
        label = target(task, int(layout))
        geom = json.loads((OUT / f"score-{task}.json").read_text())[layout][label]
        folder = OUT / key / "new"
        row = next(
            r
            for r in json.loads((folder / "geometry.json").read_text())
            if r["step"] == 0 and r["query"] == query
        )
        with np.load(folder / row["cloud"]) as data:
            pc, mask, c2w = (data[k] for k in ("pc", "target", "c2w"))
            scale = estimate_scale(pc, mask, c2w)
            obj = pc[mask] @ c2w[:3, :3].T * scale + c2w[:3, 3]
        top = float(np.quantile(obj[:, 2], 0.8))
        center = np.median(obj, axis=0)
        center[2] = (top + TABLE_Z) / 2
        for name, xyz, z in [
            ("baseline", row["baseline"], row["baseline_top"]),
            ("map", row["center"], row["top"]),
            ("table", center, top),
        ]:
            diff = np.asarray(xyz) - geom["center"]
            reports.append(
                dict(
                    scene=key,
                    query=query,
                    variant=name,
                    scale=scale if name == "table" else None,
                    center_mm=float(np.linalg.norm(diff) * 1000),
                    lateral_mm=float(np.linalg.norm(diff[:2]) * 1000),
                    height_mm=abs(float(diff[2])) * 1000,
                    top_mm=abs(z - geom["top"]) * 1000,
                )
            )
    return reports


if __name__ == "__main__":
    rows = score()
    (OUT / "geometry-score.json").write_text(json.dumps(rows, indent=2) + "\n")
    for name in ("baseline", "map", "table"):
        sub = [r for r in rows if r["variant"] == name]
        print(
            name,
            *[
                round(float(np.median([r[k] for r in sub])), 1)
                for k in ("center_mm", "lateral_mm", "height_mm", "top_mm")
            ],
        )
