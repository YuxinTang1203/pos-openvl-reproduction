"""Reconstruct each independent skill-start sensor packet without reading its outcome."""

import json
import numpy as np
import torch
from archive import ROOT, OUT, views
from pyrualean.metric_surface import load_model, reconstruct, surface_point

if __name__ == "__main__":
    root = OUT.parent / "contact-localization-ab"
    models = ROOT / "assets/pretrained-transfer"
    torch.set_num_threads(6)
    model = load_model(
        models / "map-verified.safetensors",
        models / "config.json",
        models / "torch/hub/facebookresearch_dinov2_main",
        "cpu",
    )
    manifest, geometry = {}, {}
    for path in sorted((OUT / "live").glob("*/baseline/input.npz")):
        key = path.parent.parent.name
        with np.load(path) as d:
            cams = views({k: d[k] for k in ("left", "right")})
            src = int(d.get("source_camera", 0))
            order = [src, *[i for i in range(len(cams)) if i != src]]
            pc, _, rc, c2w = reconstruct(
                model, d["rgb"][order], [cams[i] for i in order]
            )
            mask = d["mask"][rc[:, 0], rc[:, 1]]
            geometry[key] = surface_point(pc, mask, c2w)
            cloud = root / "action-clouds" / ("skill-" + key + ".npz")
            np.savez_compressed(cloud, pc=pc, c2w=c2w, target=mask)
            if not key.startswith("press_by_number"):
                manifest[key] = str(cloud.resolve())
        print(key, flush=True)
    (root / "skill-grasp-clouds.json").write_text(json.dumps(manifest, indent=2))
    (root / "skill-geometry.json").write_text(json.dumps(geometry, indent=2))
