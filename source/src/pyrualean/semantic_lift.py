"""Re-identify the named object after a lift, using only RGB and robot proprioception."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
from .multiview_lift import ROOT, views


def classify(points, stationary_pixels, carried_pixels, delta):
    votes = []
    for point, rest, carried in zip(points, stationary_pixels, carried_pixels, strict=True):
        length = np.linalg.norm(carried - rest)
        if point is None or not np.isfinite(length) or length < 4:
            votes.append("unknown")
            continue
        d0, d1 = (np.linalg.norm(point - pos) for pos in (rest, carried))
        if d1 < length / 2 and d1 < d0:
            votes.append("carried")
        elif d0 < length / 2 and d0 < d1:
            votes.append("rest")
        else:
            votes.append("unknown")
    status = "unknown"
    if delta[2] >= 0.05:
        if "carried" in votes and "rest" not in votes:
            status = "confirmed"
        if "rest" in votes and "carried" not in votes:
            status = "stationary"
    return dict(status=status, votes=votes)


def point_locations(processor, model, rgb, query):
    from PIL import Image
    from .molmo_point import predict

    ims = [Image.fromarray(im) for im in rgb]
    rc = predict(processor, model, ims, query)["rc"]
    return [
        np.asarray([p[1] * 640 / im.width, p[0] * 480 / im.height]) if p else None
        for p, im in zip(rc, ims)
    ]


def check(clip, query, delta):
    if not query or not clip.endpoint_available or delta[2] < 0.05:
        return None
    assets = ROOT / "assets/multiview"
    if not (assets / "molmo2-er/config.json").exists():
        return None
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        PYTHONPATH=os.pathsep.join([str(ROOT / "source/src"), str(assets / "molmo-deps")]),
    )
    python = ROOT / ".venv/bin/python"
    with tempfile.TemporaryDirectory(prefix="semantic-lift-") as directory:
        packet = Path(directory) / "endpoint.npz"
        np.savez(
            packet,
            rgb=clip.frames[-1],
            joints=clip.joints[-1],
            seed=clip.seed,
            delta=delta,
            query=query,
        )
        started = time.monotonic()
        try:
            result = subprocess.run(
                [
                    str(python if python.exists() else sys.executable),
                    "-m",
                    "pyrualean.semantic_lift",
                    str(packet),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=180,
            )
            return dict(
                json.loads(result.stdout.splitlines()[-1]),
                seconds=round(time.monotonic() - started, 2),
            )
        except subprocess.CalledProcessError as error:
            return {
                "status": "unknown",
                "reason": "model_error",
                "detail": (error.stderr or "")[-500:],
            }
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
            return {"status": "unknown", "reason": type(error).__name__}


if __name__ == "__main__":
    import torch
    from .molmo_point import load_model

    torch.set_num_threads(4)
    packet = np.load(sys.argv[1])
    # The simulator and SAM3 share this GPU; stage individual BF16 layers from host memory.
    from accelerate import cpu_offload

    proc, net = load_model(ROOT / "assets/multiview/molmo2-er", low_vram=True)
    device = torch.device("cuda:0")
    # Molmo reads ln_f and patch_embedding devices outside their forward calls.
    # Keep these small modules resident while the expensive layers stream from RAM.
    text = net.model.transformer
    for name, module in text.named_children():
        if name == "blocks":
            for block in module:
                cpu_offload(block, device)
        elif name == "wte":
            cpu_offload(module, device)
        else:
            module.to(device)
    vision = net.model.vision_backbone
    for name, module in vision.named_children():
        if name == "image_vit":
            module.positional_embedding.data = module.positional_embedding.data.to(device)
            module.patch_embedding.to(device)
            cpu_offload(module.transformer, device)
        else:
            cpu_offload(module, device)
    cpu_offload(net.lm_head, device)
    cameras = views(dict(zip(("left", "right"), packet["joints"])))
    projected = []
    for offset in (np.zeros(3), packet["delta"]):
        projected.append(
            [
                np.asarray([c, r]) if z > 0 else np.full(2, np.nan)
                for r, c, z in (v.project(packet["seed"] + offset) for v in cameras)
            ]
        )
    pts = point_locations(proc, net, packet["rgb"], str(packet["query"]))
    print(json.dumps(classify(pts, *projected, packet["delta"])))
