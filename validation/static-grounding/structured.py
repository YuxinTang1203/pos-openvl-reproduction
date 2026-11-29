"""Template-only control using SAM3, public camera calibration and a tabletop prior."""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pyrualean.hosts.robodojo_kinematics import TABLE_Z
from pyrualean.hosts.sam3_service import RemoteSam3
from pyrualean.openvl_geometry import calibrated_view

CAMERAS = ("cam_head", "cam_right_wrist")
PATTERN = re.compile(r"the (\w+) of the (\w+) (closer to|farther from) the blue box")


def center_on_table(mask, view):
    rows, cols = mask.nonzero()
    bottom = rows >= np.quantile(rows, 0.93)
    xy, ok = view.on_plane(
        np.array([np.median(rows[bottom])]),
        np.array([np.median(cols[bottom])]),
        TABLE_Z,
    )
    return xy[0] if ok[0] else None


def instances(sam, rgb, kind, view):
    candidates = sorted(
        sam.segment_all(rgb, text_prompt=kind), key=lambda c: c.score, reverse=True
    )
    kept = []
    for c in candidates:
        mask = c.mask
        if any((mask & other).sum() / (mask | other).sum() > 0.55 for other, _ in kept):
            continue
        center = center_on_table(mask, view)
        if center is not None:
            kept.append((mask, center))
    return kept


def predict_view(sam, rgb, view, queries):
    part_cache = {}
    reference = sam.segment(rgb, text_prompt="blue box")
    parsed = [PATTERN.fullmatch(q).groups() for q in queries]
    candidates = instances(sam, rgb, parsed[0][1], view)
    points, chosen = {}, {}
    ref = center_on_table(reference.mask, view) if reference.found else None
    for q, (part, kind, relation) in zip(queries, parsed, strict=True):
        points[q], chosen[q] = None, None
        if ref is None or len(candidates) < 2:
            continue
        ds = [np.linalg.norm(ref - xy) for _, xy in candidates]
        idx = int(np.argmin(ds) if relation == "closer to" else np.argmax(ds))
        mask = candidates[idx][0]
        chosen[q] = idx
        if (idx, part) not in part_cache:
            r, c = mask.nonzero()
            pad = max(8, round(0.20 * max(np.ptp(r), np.ptp(c))))
            r0, r1 = max(0, r.min() - pad), min(rgb.shape[0], r.max() + pad + 1)
            c0, c1 = max(0, c.min() - pad), min(rgb.shape[1], c.max() + pad + 1)
            crop = rgb[r0:r1, c0:c1]
            item = sam.segment(crop, text_prompt=f"{kind} {part}")
            point = None
            if item.found and item.mask.any():
                # Crop supplies the instance context; holes and free space stay outside the mask.
                dist = cv2.distanceTransform(
                    np.pad(item.mask.astype(np.uint8), 1), cv2.DIST_L2, 5
                )[1:-1, 1:-1]
                y, x = np.unravel_index(dist.argmax(), dist.shape)
                point = [int(y + r0), int(x + c0)]
            part_cache[idx, part] = point
        points[q] = part_cache[idx, part]
    return (
        points,
        [mask for mask, _ in candidates],
        {
            "candidates": len(candidates),
            "has_reference": ref is not None,
            "chosen_indices": chosen,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sam-url", default="http://127.0.0.1:47821")
    args = parser.parse_args()
    sam = RemoteSam3(args.sam_url)
    for f in sorted(args.out.glob("*/tasks.json")):
        folder = f.parent
        queries = [t["query"] for t in json.loads(f.read_text())["tasks"]]
        metas = json.loads((folder / "cameras.json").read_text())
        pred = {q: {"rc": []} for q in queries}
        diagnostics = {}
        masks = {}
        for c in CAMERAS:
            pts, regions, diagnostics[c] = predict_view(
                sam,
                np.asarray(Image.open(folder / f"{c}.png")),
                calibrated_view(metas[c]),
                queries,
            )
            masks.update({f"{c}_{i}": m for i, m in enumerate(regions)})
            for q in queries:
                pred[q]["rc"].append(pts[q])
        np.savez_compressed(folder / "candidates.npz", **masks)
        (folder / "structured.json").write_text(
            json.dumps({"predictions": pred, "diagnostics": diagnostics}, indent=2)
        )
        print(folder.name, flush=True)
