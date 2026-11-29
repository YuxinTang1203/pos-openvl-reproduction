#!/usr/bin/env python3
"""Compare manual head/wrist and two-wrist observations of the tube tip."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from measure import draw_panel, measure

HERE = Path(__file__).resolve().parent
TUBES = {"tube1": "left", "tube2": "right"}


def pair(first, second, points, reference, rng):
    result = measure({"head": first, "second": second}, "second", *points, reference, rng)
    result["reprojection_px"] = result.pop("reprojection_px_head_wrist")
    result["images"] = [first["image"], second["image"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=HERE / "oblique" / "capture.json")
    parser.add_argument("--points", type=Path, default=HERE / "oblique" / "points.json")
    parser.add_argument("--out", type=Path, default=HERE / "oblique")
    args = parser.parse_args()
    captures = json.loads(args.capture.read_text())["captures"]
    points = json.loads(args.points.read_text())
    home = captures["home"]
    rng = np.random.default_rng(0)
    sheet = Image.new("RGB", (1008, 508), "white")
    features, hashes = {}, {}
    for index, (tube, side) in enumerate(TUBES.items()):
        oblique = captures[side]
        camera = f"cam_{side}_wrist"
        views = {
            "head": home["cameras"]["cam_head"],
            "home_wrist": home["cameras"][camera],
            "oblique_wrist": oblique["cameras"][camera],
        }
        # The centre of the narrow flat face in the USD mesh is the rigid
        # object's local origin. These live poses are used only for scoring.
        initial_ref = np.asarray(home["offline_ground_truth"][tube]["position_m"])
        final_ref = np.asarray(oblique["offline_ground_truth"][tube]["position_m"])
        movement = float(np.linalg.norm(final_ref - initial_ref) * 1000)
        if movement > 0.5:
            raise ValueError(f"{tube} moved {movement:.3f} mm; cross-time correspondence is invalid")
        baseline = pair(
            views["head"], views["home_wrist"],
            [points[tube]["head"], points[tube]["home_wrist"]], initial_ref, rng,
        )
        new = pair(
            views["home_wrist"], views["oblique_wrist"],
            [points[tube]["home_wrist"], points[tube]["oblique_wrist"]],
            (initial_ref + final_ref) / 2, rng,
        )
        features[tube] = {
            "tip_motion_between_frames_mm": movement,
            "head_plus_home_wrist": baseline,
            "home_plus_oblique_wrist": new,
            "distance_to_reference_reduction_mm": (
                baseline["distance_to_reference_mm"] - new["distance_to_reference_mm"]
            ),
        }
        for col, (name, view) in enumerate(views.items()):
            frame = args.capture.parent / view["image"]
            hashes[view["image"]] = hashlib.sha256(frame.read_bytes()).hexdigest()
            with Image.open(frame) as image:
                rgb = np.array(image.convert("RGB"))
            draw_panel(sheet, (col * 340, index * 254), rgb, points[tube][name],
                       f"{tube} - {name}")

    args.out.mkdir(parents=True, exist_ok=True)
    output = {
        "layout": 0,
        "pixel_order": "row, col in original RGB",
        "max_reprojection_px": 2.0,
        "reference": "Live RoboDojo rigid poses, local xyz=(0,0,0) at centre of narrow end face",
        "rgb_file_sha256": hashes,
        "features": features,
    }
    (args.out / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    sheet.save(args.out / "annotations.png")


if __name__ == "__main__":
    main()
