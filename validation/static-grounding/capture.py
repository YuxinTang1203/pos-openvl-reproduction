"""Render inputs and assessor-only labels, run the native locate and OpenVL grounding tools."""

import argparse
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pyrualean._backend import ToolError
from pyrualean.hosts import robodojo_native as native
from pyrualean.hosts import robodojo_tools as tools
from pyrualean.hosts.sam3_service import RemoteSam3
from pyrualean.mast3r_auto_v36 import meta
from pyrualean.openvl_grounding import LocalGroundingClient
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from scenes import OBJECTS, VIEWS, Scene, tasks


class ObserveFirstMask:
    def __init__(self, sam):
        self.sam = sam
        self.calls = []

    def segment(self, image, **options):
        value = self.sam.segment(image, **options)
        self.calls.append(value)
        return value


def interior(mask):
    if not mask.any():
        return None
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return list(map(int, np.unravel_index(dist.argmax(), dist.shape)))


def capture(scene, kind, layout, folder, sam):
    obs = scene.get_obs()
    folder.mkdir(parents=True, exist_ok=True)
    grounding = LocalGroundingClient(sam)
    labels = {}
    metadata = {}
    counts = {}
    for camera in VIEWS:
        rgb = obs["vision"][camera]["color"]
        image = folder / f"{camera}.png"
        Image.fromarray(rgb).save(image)
        result = grounding.execute(
            "Visual_Grounding_Tool",
            {
                "image_base64": base64.b64encode(image.read_bytes()).decode(),
                "query": kind,
            },
            tool_call_id=camera,
        )["result"]
        counts[camera] = result["num_masks"]
        overlay = (
            base64.b64decode(result["rendered_image_b64"])
            if counts[camera]
            else image.read_bytes()
        )
        with Image.open(io.BytesIO(overlay)) as viz:
            assert viz.size == (rgb.shape[1], rgb.shape[0])
            viz.convert("RGB").save(folder / f"{camera}-openvl.png")
        metadata[camera] = meta(tools._view(camera, tools._shown(obs)))
        ids, depth = scene.truth_images(camera)
        for part in OBJECTS[kind]:
            instance, visible = scene.labels(ids, part)
            labels[f"{camera}_{part}"] = visible
        labels[f"{camera}_instance"] = instance
        labels[f"{camera}_depth"] = depth
    np.savez_compressed(folder / "assessor.npz", **labels)
    (folder / "cameras.json").write_text(json.dumps(metadata))
    trace = ObserveFirstMask(sam)
    toolkit = native.NativeToolkit(scene, trace, folder, colour_only=True)
    robot = RobodojoOfficialColourRobot(
        native.NativeBackend(toolkit), primitives="no-vla"
    )
    trials = list(tasks(kind, layout))
    native_results = {}
    for t in trials:
        noun = t["instance"]
        for cam in VIEWS:
            key = (noun, cam)
            if key not in native_results:
                trace.calls.clear()
                seen = robot.locate(noun, cam)
                mask = trace.calls[0].mask
                assigned = None
                if mask is not None and mask.any():
                    shares = [
                        float((labels[f"{cam}_instance"][mask] == idx).mean())
                        for idx in (0, 1)
                    ]
                    assigned = int(np.argmax(shares)) if max(shares) > 0.5 else -1
                native_results[key] = {
                    "found": seen.found,
                    "assigned": assigned,
                    "center_xyz": seen.center_xyz,
                }
            t.setdefault("locate", {})[cam] = native_results[key]
        src = VIEWS[0]
        mask = labels[f"{src}_{t['part']}"] & (labels[f"{src}_instance"] == t["target"])
        t["oracle_anchor_rc"] = interior(mask)
        # Run locate again to ensure back_project reads the requested instance's scene state.
        if t["oracle_anchor_rc"] is not None and robot.locate(noun, src).found:
            try:
                point = robot.back_project(*t["oracle_anchor_rc"], camera=src)
                t["locate_oracle_surface"] = {
                    "xyz": point.xyz,
                    "surface": point.surface,
                }
            except ToolError:
                pass
    (folder / "tasks.json").write_text(
        json.dumps({"openvl_candidates": counts, "tasks": trials}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sam-url", default="http://127.0.0.1:47821")
    args = parser.parse_args()
    for kind in OBJECTS:
        for layout in (0, 1):
            scene = Scene(kind, layout)
            try:
                print("Capture", kind, layout, flush=True)
                capture(
                    scene,
                    kind,
                    layout,
                    args.out / f"{kind}-{layout}",
                    RemoteSam3(args.sam_url),
                )
            finally:
                scene.close()
