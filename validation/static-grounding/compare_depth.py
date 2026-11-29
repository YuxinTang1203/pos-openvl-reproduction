"""Compare geometry backends on frozen object-then-part predictions."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image
from pyrualean.hosts.sam3_service import RemoteSam3
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.part_geometry import native_point, ray_point, stereo_point
from scenes import VIEWS, Scene
from scipy.spatial import cKDTree
from score import measured, surface

METHODS = ("locate", "stereo", "mast3r", "rays")


def run_scene(folder, sam):
    kind, layout = folder.name.rsplit("-", 1)
    scene = Scene(kind, int(layout))
    try:
        obs = scene.get_obs()
        images = [
            np.array(Image.open(folder / f"{c}.png").convert("RGB")) for c in VIEWS
        ]
        assert all(
            np.array_equal(obs["vision"][c]["color"], im)
            for c, im in zip(VIEWS, images, strict=True)
        )
        obs["vision"] = {c: {"color": im} for c, im in zip(VIEWS, images, strict=True)}
        cams = json.loads((folder / "cameras.json").read_text())
        metas = [cams[c] for c in VIEWS]
        views = list(map(calibrated_view, metas))
        grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
        pred = json.loads((folder / "crop-points.json").read_text())
        tasks = json.loads((folder / "tasks.json").read_text())["tasks"]
        rows = []
        with (
            np.load(folder / "matches.npz") as matches,
            np.load(folder / "assessor.npz") as truth,
        ):
            for task in tasks:
                src, wrist = pred[task["query"]]["rc"]
                raw = {m: (None, "no_prediction") for m in METHODS}
                if src is not None:
                    raw["locate"] = native_point(
                        scene, sam, pred[task["instance"]]["rc"][0], src
                    )
                if src is not None and wrist is not None:
                    raw["stereo"] = stereo_point(metas, views, grays, src, wrist)
                    for name, point in [
                        ("mast3r", measured(matches, src, wrist)),
                        ("rays", ray_point(metas, src, wrist)),
                    ]:
                        raw[name] = (
                            point,
                            "accepted" if point is not None else "geometry_gate",
                        )
                depth = truth[VIEWS[0] + "_depth"]
                pixels = np.argwhere(
                    truth[VIEWS[0] + "_" + task["part"]]
                    & (truth[VIEWS[0] + "_instance"] == task["target"])
                )
                tree = cKDTree(surface(views[0], depth, pixels))
                row = {"scene": folder.name, "query": task["query"], "rc": [src, wrist]}
                for name, (xyz, reason) in raw.items():
                    row[name] = {
                        "status": reason,
                        "xyz_m": None,
                        "region_mm": None,
                        "anchor_mm": None,
                    }
                    if xyz is not None:
                        row[name].update(
                            xyz_m=xyz.tolist(),
                            region_mm=float(tree.query(xyz)[0] * 1000),
                            anchor_mm=float(
                                np.linalg.norm(xyz - surface(views[0], depth, src))
                                * 1000
                            ),
                        )
                rows.append(row)
        return rows
    finally:
        scene.close()


def summarize(rows, names):
    out = {}
    for m in names:
        returned = [r[m] for r in rows if r[m]["xyz_m"] is not None]
        out[m] = {
            "returned": len(returned),
            "within_5mm": sum(v["region_mm"] <= 5 for v in returned),
            **{
                field: median(v[field] for v in returned) if returned else None
                for field in ("region_mm", "anchor_mm")
            },
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sam-url", default="http://127.0.0.1:47821")
    args = parser.parse_args()
    rows = []
    for f in sorted(args.run.glob("*/crop-points.json")):
        rows.extend(run_scene(f.parent, RemoteSam3(args.sam_url)))
        print(f.parent.name, flush=True)
    assert len(rows) == 24
    common = {}
    for n in (2, 3):
        for group in itertools.combinations(METHODS[:3], n):
            subset = [r for r in rows if all(r[m]["xyz_m"] is not None for m in group)]
            common["+".join(group)] = summarize(subset, group)
    result = {
        "overall": summarize(rows, METHODS),
        "common": common,
        "queries": len(rows),
        "trials": rows,
    }
    (args.run / "geometry-comparison.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result["overall"], indent=2))
