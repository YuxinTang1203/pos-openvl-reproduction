"""Cache exact sensor packet inference before starting the simulator on a shared GPU."""

import argparse
import json
from pathlib import Path
import numpy as np
from archive import OUT
from live_infer import infer, load, load_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    root = parser.parse_args().models
    model = load_model(
        root / "map-verified.safetensors",
        root / "config.json",
        root / "torch/hub/facebookresearch_dinov2_main",
        "cuda",
    )
    grasp = load(root / "contact-inference", "cuda")
    for packet in sorted((OUT / "live").glob("*/baseline/input.npz")):
        with np.load(packet) as obs:
            result = infer(
                obs, model, None if "press_by_number" in str(packet) else grasp
            )
        (packet.parent / "model-cache.json").write_text(json.dumps(result) + "\n")
        print(
            packet.parent.parent.name,
            result["valid"],
            len(result.get("poses", [])),
            flush=True,
        )
