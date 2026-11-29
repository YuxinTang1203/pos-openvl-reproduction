"""Run the same local Molmo2-ER on plain RGB and on OpenVL candidate overlays."""

import argparse
import json
from pathlib import Path

from PIL import Image
from pyrualean.molmo_point import load_model, predict

CAMERAS = ("cam_head", "cam_right_wrist")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", default="assets/multiview/molmo2-er")
    p.add_argument(
        "--offload",
        action="store_true",
        help="Stage BF16 weights from RAM and execute layers on CUDA.",
    )
    args = p.parse_args()
    processor, model = load_model(args.weights, args.offload)
    for path in sorted(args.out.glob("*/tasks.json")):
        folder = path.parent
        tasks = json.loads(path.read_text())["tasks"]
        queries = list(
            dict.fromkeys(t[k] for k in ("instance", "query") for t in tasks)
        )
        pred = {}
        for name, suffix in [("rgb", ""), ("openvl", "-openvl")]:
            images = [
                Image.open(folder / f"{c}{suffix}.png").convert("RGB") for c in CAMERAS
            ]
            pred[name] = {q: predict(processor, model, images, q) for q in queries}
            print(folder.name, name, [v["rc"] for v in pred[name].values()], flush=True)
        pred["precision"] = (
            "bf16 CUDA layer offload" if args.offload else "NF4 with BF16 compute"
        )
        (folder / "points.json").write_text(json.dumps(pred, indent=2))


if __name__ == "__main__":
    main()
