"""Paired comparison of full-frame pointing and object-conditioned OpenVL zoom."""

import argparse
import json
from pathlib import Path
from statistics import median

from openvlharness.services.tools.zoom_in_image_by_bbox.tool import Zoom_In_Tool
from PIL import Image
from point import CAMERAS, load_model, predict
from pyrualean.part_grounding import crop_image
from score import evaluate


def crop(path, point, zoom):
    with Image.open(path) as image:
        return crop_image(image.convert("RGB"), point, zoom)


def infer(folder, processor, model, zoom):
    prior = json.loads((folder / "points.json").read_text())
    assert prior["precision"] == "NF4 with BF16 compute"
    predictions = {}
    for task in json.loads((folder / "tasks.json").read_text())["tasks"]:
        noun = task["instance"]
        selection = prior["rgb"][noun]
        predictions[noun] = selection
        centers = selection["rc"]
        crops, boxes, views = [], [], []
        for i, (camera, point) in enumerate(zip(CAMERAS, centers, strict=True)):
            if point is not None:
                image, box = crop(folder / f"{camera}.png", point, zoom)
                crops.append(image)
                boxes.append(box)
                views.append(i)
        query = f"the {task['part']} of the {noun.split()[1]} nearest the center of the image"
        local = (
            predict(processor, model, crops, query) if crops else {"raw": "", "rc": []}
        )
        mapped = [None] * len(CAMERAS)
        for i, point, box in zip(views, local["rc"], boxes, strict=True):
            if point is not None:
                mapped[i] = [point[0] + box[1], point[1] + box[0]]
        predictions[task["query"]] = {
            "rc": mapped,
            "crop_query": query,
            "views": views,
            "crop_xyxy": boxes,
            "local": local,
        }
    (folder / "crop-points.json").write_text(json.dumps(predictions, indent=2) + "\n")
    return predictions


def summarize(rows):
    metrics = {}
    for method in ("rgb", "crop"):
        trials = [r[method] for r in rows]
        errors = [
            t["two_view"]["region_error_mm"]
            for t in trials
            if t["two_view"]["region_error_mm"] is not None
        ]
        metrics[method] = {
            "part_hits": sum(v["part"] for t in trials for v in t["views"]),
            "views": 2 * len(rows),
            "queries": len(rows),
            "both_hit": sum(all(v["part"] for v in t["views"]) for t in trials),
            "returns_3d": len(errors),
            "median_mm": median(errors) if errors else None,
            "within_5mm": sum(e <= 5 for e in errors),
        }
    paired = [
        r
        for r in rows
        if all(r[m]["two_view"]["region_error_mm"] is not None for m in ("rgb", "crop"))
    ]
    metrics["both_returned"] = {
        "count": len(paired),
        **{
            m: median(r[m]["two_view"]["region_error_mm"] for r in paired)
            if paired
            else None
            for m in ("rgb", "crop")
        },
    }
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--weights", default="assets/multiview/molmo2-er")
    args = p.parse_args()
    processor, model = load_model(args.weights)
    zoom = Zoom_In_Tool()
    rows = []
    for path in sorted(args.run.glob("*/tasks.json")):
        preds = infer(path.parent, processor, model, zoom)
        rows.extend(evaluate(path.parent, {"crop": preds}))
        print(path.parent.name, flush=True)
    assert len(rows) == 24
    out = {
        "overall": summarize(rows),
        "by_category": {
            k: summarize([r for r in rows if r["scene"].startswith(k + "-")])
            for k in ("mug", "pitcher", "drawer")
        },
        "trials": rows,
    }
    (args.run / "crop-comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["overall"], indent=2))


if __name__ == "__main__":
    main()
