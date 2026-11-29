#!/usr/bin/env python3
"""Export SAM3 text candidates for the four saved wrist images."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pyrualean.hosts.sam3_local import shared

HERE = Path(__file__).resolve().parent
PROMPT = "test tube"
IMAGE_NAMES = (
    "home_cam_left_wrist.png",
    "oblique_left_cam_left_wrist.png",
    "home_cam_right_wrist.png",
    "oblique_right_cam_right_wrist.png",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "automatic" / "masks")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    segmenter = shared(args.checkpoint)
    evidence = {}
    for name in IMAGE_NAMES:
        source = HERE / "oblique" / name
        with Image.open(source) as image:
            candidates = segmenter.segment_all(
                np.asarray(image.convert("RGB")), text_prompt=PROMPT, min_score=0.2
            )
        rows = []
        for index, candidate in enumerate(candidates):
            filename = f"{source.stem}_{index}.png"
            Image.fromarray(candidate.mask.astype(np.uint8) * 255).save(args.out / filename)
            rows.append({
                "mask": filename, "score": float(candidate.score),
                "area_px": int(candidate.mask.sum()),
            })
        evidence[name] = {
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "candidates": rows,
        }
        print(name, rows, flush=True)
    (args.out / "manifest.json").write_text(
        json.dumps({"prompt": PROMPT, "min_score": 0.2, "images": evidence}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
