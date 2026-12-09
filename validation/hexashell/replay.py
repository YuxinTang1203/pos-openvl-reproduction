"""Replay both RoboDojo geometry implementations on the same recorded masks."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from hexashell.motion.rig import ROBODOJO
from hexashell.state import ArmReading, Snapshot
from hexashell.vision.cameras import Camera, WRIST_MOUNT
from hexashell.vision.sam3_client import Segment
from hexashell.vision.scene import Scene, View
from pyrualean.hosts import robodojo_sight as pyrua


def read_packets(dataset):
    targets = defaultdict(list)
    for case in json.loads((dataset / "manifest.json").read_text())["cases"]:
        targets[case["scene"], case["target"]].append(case)
    for (scene, target), cases in targets.items():
        images, cameras, masks = {}, {}, {}
        for case in cases:
            path = dataset / case["packet"]
            if sha256(path.read_bytes()).hexdigest() != case["sha256"]:
                raise ValueError(f"Frozen packet hash mismatch: {path}")
            wrist = case["camera"].removeprefix("cam_")
            head_calib, wrist_calib = case["cameras"]
            with np.load(path, allow_pickle=False) as packet:
                if "head" in images and (head_calib != cameras["head"] or not all(
                    np.array_equal(packet[key], old) for key, old in (
                        ("rgb_a", images["head"]), ("mask_a", masks["head"][0])
                    )
                )):
                    raise ValueError(f"Head observation differs across wrist packets: {scene}/{target}")
                images.update(head=packet["rgb_a"], **{wrist: packet["rgb_b"]})
                masks.update(head=[packet["mask_a"]], **{wrist: packet["masks_b"]})
                cameras.update(head=head_calib, **{wrist: wrist_calib})
        if set(cameras) != {"head", "left_wrist", "right_wrist"}:
            raise ValueError(f"Expected three camera observations for {scene}/{target}")
        yield scene, target, cases[0]["query"], cases[0]["table_z_m"], images, cameras, masks


class FrozenSegmenter:
    def __init__(self, query, images, masks):
        self.query = query
        self.masks = {id(image): masks[name] for name, image in images.items()}
        self.point_calls = 0

    def health(self):
        return {"ok": True}

    def close(self):
        pass

    def segment(self, image, *, text=None, **prompt):
        if text is None:
            self.point_calls += 1
            return []
        if text != self.query:
            return []
        candidates = []
        for mask in self.masks[id(image)]:
            mask = np.asarray(mask, bool)
            rows, cols = np.nonzero(mask)
            if rows.size:
                box = tuple(map(int, (cols.min(), rows.min(), cols.max(), rows.max())))
                candidates.append(Segment(mask, 1.0, box, int(rows.size)))
        return candidates


def replay(query, table_z, images, cameras, masks, *, observe=None):
    if not np.isclose(table_z, ROBODOJO.table_z):
        raise ValueError(f"Frozen table height {table_z} differs from the upstream rig")
    # The manifests document q=0. Recover link6 from its recorded camera pose.
    arms = {
        arm: ArmReading(np.zeros(6), np.asarray(cameras[f"{arm}_wrist"]["extrinsic_matrix"])
                        @ np.linalg.inv(WRIST_MOUNT), 1.0)
        for arm in ("left", "right")
    }
    views = {}
    prior_views = {}
    for name, meta in cameras.items():
        k, pose = np.asarray(meta["intrinsic_matrix"]), np.asarray(meta["extrinsic_matrix"])
        h, w = meta["shape"]
        camera = Camera(name, float(k[0, 0]), pose, w, h, k=k)
        views[name] = View(name, 0, camera, images[name], arms)
        prior_views[name] = pyrua.View(k, pose, (h, w))

    segmenter = FrozenSegmenter(query, images, masks)
    scene = Scene("frozen", client=segmenter)
    scene.bind(SimpleNamespace(snap=Snapshot(0, arms, images, query)))
    scene._views = (0, views)  # Use the packet calibration for the upstream RGB geometry.
    try:
        source = scene.find("head", query)[0]
        started = perf_counter()
        thing = scene.measure(source)
        elapsed = perf_counter() - started
        if observe is not None:
            observe(scene, thing)
    finally:
        scene.close()

    # Give both implementations the same masks, calibrations and occlusion pixels.
    candidates = [
        [pyrua.Sight(prior_views[name], mask, views[name].robot) for mask in masks[name]]
        for name in ("left_wrist", "right_wrist") if len(masks[name])
    ]
    started = perf_counter()
    old = pyrua.measure(pyrua.Sight(prior_views["head"], source.pixels), candidates, base_z=table_z)
    return {
        "wrist_candidates": {name: len(items) for name, items in masks.items() if name != "head"},
        "hexashell": {
            "found": thing.found, "views": thing.views, "center_m": thing.center_xyz,
            "size_m": thing.size, "reported_error_mm": thing.err_mm, "warning": thing.warning,
            "why_missing": thing.why_missing, "notes": thing.notes, "measure_s": elapsed,
            "unavailable_point_segment_calls": segmenter.point_calls,
        },
        "pyrua": {
            "found": old is not None, "views": old["views"] if old else 0,
            "height_m": old["height_m"] if old else None, "match": old["match"] if old else None,
            "measure_s": perf_counter() - started,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = []
    for scene, target, query, *packet in read_packets(args.dataset):
        result = replay(query, *packet)
        results.append({"scene": scene, "target": target, "query": query, **result})
        print(scene, query, result["hexashell"]["views"], result["pyrua"]["views"], flush=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
