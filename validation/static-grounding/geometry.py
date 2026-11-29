"""Match the two RGB views, then triangulate with PyRUA's calibrated solver."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pyrualean.mast3r_geometry import Mast3rMatcher, triangulate
from scenes import VIEWS


def measure(folder, matcher):
    a, b = VIEWS
    rgb = [np.asarray(Image.open(folder / f"{v}.png").convert("RGB")) for v in VIEWS]
    cameras = json.loads((folder / "cameras.json").read_text())
    pairs = matcher.match(*rgb)
    geom = triangulate(cameras[a], cameras[b], pairs["rc_a"], pairs["rc_b"])
    valid = geom["accepted"]
    np.savez_compressed(
        folder / "matches.npz",
        source=pairs["rc_a"][valid],
        other=pairs["rc_b"][valid],
        xyz=geom["xyz_m"][valid],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--repo", default="assets/multiview/mast3r")
    p.add_argument("--weights", default="assets/multiview/model")
    args = p.parse_args()
    matcher = Mast3rMatcher(args.repo, args.weights, sample_stride=4)
    for folder in sorted(args.out.glob("*/cameras.json")):
        measure(folder.parent, matcher)
        print("Matched", folder.parent.name, flush=True)
