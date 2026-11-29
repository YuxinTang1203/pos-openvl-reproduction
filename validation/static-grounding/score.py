"""Score fixed RGB predictions against the simulator's separately rendered labels."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from pyrualean.openvl_geometry import calibrated_view
from scipy.spatial import cKDTree

VIEWS = ("cam_head", "cam_right_wrist")


def classify(labels, camera, part, target, rc):
    if rc is None:
        return {"assigned": None, "instance": False, "part": False}
    ij = tuple(rc)
    chosen = int(labels[camera + "_instance"][ij])
    return {
        "assigned": chosen,
        "instance": chosen == target,
        "part": chosen == target and bool(labels[camera + "_" + part][ij]),
    }


def measured(matches, anchor, second=None):
    if anchor is None or not len(matches["source"]):
        return None
    d = np.linalg.norm(matches["source"] - anchor, axis=1)
    if second is not None:
        d = np.where(np.linalg.norm(matches["other"] - second, axis=1) <= 12, d, np.inf)
    i = d.argmin()
    if d[i] <= 3:
        return matches["xyz"][i]
    return None


def surface(view, depth, rc):
    r, c = np.asarray(rc).T
    return view.pos + view.rays(r, c) * np.expand_dims(depth[r, c], -1)


def errors(xyz, anchor, depth, view, region_tree):
    if xyz is None or anchor is None:
        return {"anchor_error_mm": None, "region_error_mm": None}
    return {
        "anchor_error_mm": float(
            1000 * np.linalg.norm(xyz - surface(view, depth, anchor))
        ),
        "region_error_mm": float(1000 * region_tree.query(xyz)[0]),
    }


def evaluate(path, extra_predictions=None):
    d = json.loads((path / "tasks.json").read_text())
    predictions = json.loads((path / "points.json").read_text())
    structured = json.loads((path / "structured.json").read_text())
    predictions.update(extra_predictions or {})
    predictions["structured"] = structured["predictions"]
    view = calibrated_view(json.loads((path / "cameras.json").read_text())[VIEWS[0]])
    rows = []
    with (
        np.load(path / "assessor.npz") as labels,
        np.load(path / "matches.npz") as matches,
        np.load(path / "candidates.npz") as masks,
    ):
        src = VIEWS[0]
        depth = labels[src + "_depth"]
        for task in d["tasks"]:
            part, target = task["part"], task["target"]
            pixels = np.argwhere(
                labels[src + "_" + part] & (labels[src + "_instance"] == target)
            )
            tree = cKDTree(surface(view, depth, pixels))
            oracle = task["oracle_anchor_rc"]
            row = {
                "scene": path.name,
                "query": task["query"],
                "instance_query": task["instance"],
                "target": target,
                "part": part,
                "openvl_candidates": d["openvl_candidates"],
                "locate": task["locate"],
            }
            row["oracle_mast3r"] = errors(
                measured(matches, oracle), oracle, depth, view, tree
            )
            base = task.get("locate_oracle_surface", {})
            row["oracle_locate"] = {
                "surface": base.get("surface"),
                **errors(base.get("xyz"), oracle, depth, view, tree),
            }
            for method in ("structured", "rgb", "openvl", *(extra_predictions or {})):
                points = predictions[method][task["query"]]["rc"]
                semantic = [
                    classify(labels, c, part, target, p)
                    for c, p in zip(VIEWS, points, strict=True)
                ]
                verified_xyz = (
                    measured(matches, points[0], points[1])
                    if all(p is not None for p in points)
                    else None
                )
                verified = errors(verified_xyz, points[0], depth, view, tree)
                ids = []
                for j, c in enumerate(VIEWS):
                    if method == "structured":
                        ix = structured["diagnostics"][c]["chosen_indices"][
                            task["query"]
                        ]
                        selected = None
                        if ix is not None:
                            labs = labels[c + "_instance"][masks[f"{c}_{ix}"]]
                            shares = [(labs == i).mean() for i in (0, 1)]
                            selected = (
                                int(np.argmax(shares)) if max(shares) > 0.5 else -1
                            )
                    else:
                        rc = predictions[method][task["instance"]]["rc"][j]
                        selected = classify(labels, c, part, target, rc)["assigned"]
                    ids.append(selected)
                row[method] = dict(
                    instance_only=ids,
                    views=semantic,
                    two_view=verified,
                    **errors(
                        measured(matches, points[0]), points[0], depth, view, tree
                    ),
                )
            rows.append(row)
    return rows


def med(items):
    nums = [x for x in items if x is not None]
    return round(median(nums), 2) if nums else None


def summarize(rows):
    out = {"queries": len(rows)}
    baseline = [v["assigned"] for row in rows for v in row["locate"].values()]
    out["locate"] = {
        "views": len(baseline),
        "no_mask": baseline.count(None),
        "instance_hits": sum(
            v["assigned"] == r["target"] for r in rows for v in r["locate"].values()
        ),
    }
    for method in ("structured", "rgb", "openvl"):
        trials = [r[method] for r in rows]
        views = [v for t in trials for v in t["views"]]
        available = [t for t in trials if t["region_error_mm"] is not None]
        verified = [
            t["two_view"]["region_error_mm"]
            for t in trials
            if t["two_view"]["region_error_mm"] is not None
        ]
        out[method] = {
            "two_view_3d_returns": len(verified),
            "two_view_median_region_mm": med(verified),
            "two_view_within_5mm": sum(v <= 5 for v in verified),
            "views": len(views),
            "no_point": sum(v["assigned"] is None for v in views),
            "instance_hits": sum(v["instance"] for v in views),
            "part_hits": sum(v["part"] for v in views),
            "both_views_correct_instance": sum(
                all(v["instance"] for v in t["views"]) for t in trials
            ),
            "both_views_correct_part": sum(
                all(v["part"] for v in t["views"]) for t in trials
            ),
            "returned_3d": len(available),
            "median_3d_target_region_mm": med(t["region_error_mm"] for t in available),
            "within_5mm_target_region": sum(
                t["region_error_mm"] <= 5 for t in available
            ),
        }
    for method in ("oracle_mast3r", "oracle_locate"):
        vals = [r[method]["anchor_error_mm"] for r in rows]
        out[method] = {
            "returned": sum(x is not None for x in vals),
            "median_anchor_error_mm": med(vals),
        }
    unique = {(r["scene"], r["instance_query"]): r for r in rows}.values()
    for method in ("locate", "structured", "rgb", "openvl"):
        selections = []
        for r in unique:
            ids = (
                [r["locate"][c]["assigned"] for c in VIEWS]
                if method == "locate"
                else r[method]["instance_only"]
            )
            selections.extend((v, r["target"]) for v in ids)
        out[method]["instance_only"] = {
            "views": len(selections),
            "correct": sum(v == t for v, t in selections),
            "other_instance": sum(v in (0, 1) and v != t for v, t in selections),
            "background_or_ambiguous": sum(v == -1 for v, _ in selections),
            "abstained": sum(v is None for v, _ in selections),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    rows = []
    for f in sorted(args.run.glob("*/tasks.json")):
        rows.extend(evaluate(f.parent))
    if len(rows) != 24:
        raise RuntimeError(f"Expected all 24 cases, got {len(rows)}")
    result = {
        "protocol": {
            "model": "allenai/Molmo2-ER",
            "revision": "dab22564403d2607855bb1fffb0721285b445081",
            "precision": sorted(
                {
                    json.loads(p.read_text())["precision"]
                    for p in args.run.glob("*/points.json")
                }
            ),
            "cameras": list(VIEWS),
            "extra_capture_steps_per_query": 0,
            "source_match_radius_px": 3,
            "second_view_match_radius_px": 12,
            "target_region_success_mm": 5,
            "truth": "separate single-sample MuJoCo part IDs and metric depth",
            "end_to_end_episodes": 0,
        },
        "overall": summarize(rows),
        "by_category": {
            k: summarize([r for r in rows if r["scene"].startswith(k + "-")])
            for k in ("mug", "pitcher", "drawer")
        },
        "trials": rows,
    }
    (args.run / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["overall"], indent=2))
