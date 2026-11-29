#!/usr/bin/env python3
"""Estimate tube tips from saved SAM3 masks and RGB and score the fixed replay.

The detector operates on pixels only. Calibrations, manual annotations and
simulator poses are used after detection, for triangulation and comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from measure import draw_panel
from measure_oblique import TUBES, pair
from pyrualean.robodojo_insert_geometry import locate_end_face

HERE = Path(__file__).resolve().parent



def choose_mask(directory, candidates):
    # The wrist was aimed at the target. The other instances in these crops
    # are partial tubes at the image boundary. Prefer the largest complete mask.
    for candidate in sorted(candidates, key=lambda item: item["area_px"], reverse=True):
        with Image.open(directory / candidate["mask"]) as image:
            mask = np.array(image) > 0
        if not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()):
            return candidate, mask
    raise ValueError("SAM3 did not find an untruncated target")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", type=Path, default=HERE / "automatic" / "masks")
    parser.add_argument("--out", type=Path, default=HERE / "automatic")
    args = parser.parse_args()
    fixture = HERE / "oblique"
    manifests = json.loads((args.masks / "manifest.json").read_text())
    captures = json.loads((fixture / "capture.json").read_text())["captures"]
    manual_points = json.loads((fixture / "points.json").read_text())
    manual_3d = json.loads((fixture / "results.json").read_text())["features"]
    rng = np.random.default_rng(0)
    sheet = Image.new("RGB", (672, 508), "white")
    results = {}
    for row, (tube, side) in enumerate(TUBES.items()):
        camera = f"cam_{side}_wrist"
        home = captures["home"]
        oblique = captures[side]
        views = [home["cameras"][camera], oblique["cameras"][camera]]
        points = []
        per_view = {}
        for col, (tag, view) in enumerate(zip(("home_wrist", "oblique_wrist"), views, strict=True)):
            frame = fixture / view["image"]
            source = manifests["images"][frame.name]
            if hashlib.sha256(frame.read_bytes()).hexdigest() != source["sha256"]:
                raise ValueError(f"RGB image does not match saved mask provenance: {frame.name}")
            with Image.open(frame) as image:
                rgb = np.array(image.convert("RGB"))
            candidate, mask = choose_mask(args.masks, source["candidates"])
            centre, contour, fit = locate_end_face(rgb, mask)
            manual = np.asarray(manual_points[tube][tag])
            points.append(centre)
            per_view[tag] = {
                "image": frame.name, "sam3": candidate, "automatic_rc": centre.tolist(),
                "manual_rc": manual.tolist(),
                "distance_from_manual_px": float(np.linalg.norm(centre - manual)),
                **fit,
            }
            draw_panel(sheet, (col * 340, row * 254), rgb, manual, f"{tube} - {tag}",
                       refined=centre, rim=contour)

        reference = np.mean([
            capture["offline_ground_truth"][tube]["position_m"] for capture in (home, oblique)
        ], axis=0)
        automatic = pair(*views, points, reference, rng)
        manual = manual_3d[tube]["home_plus_oblique_wrist"]
        results[tube] = {
            "views": per_view,
            "automatic_triangulation": automatic,
            "manual_triangulation": manual,
            "automatic_minus_manual_error_mm": (
                automatic["distance_to_reference_mm"] - manual["distance_to_reference_mm"]
            ),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    output = {
        "layout": 0,
        "sam3_prompt": manifests["prompt"],
        "max_reprojection_px": 2.0,
        "pixel_order": "row, col",
        "features": results,
    }
    (args.out / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    sheet.save(args.out / "annotations.png")


if __name__ == "__main__":
    main()
