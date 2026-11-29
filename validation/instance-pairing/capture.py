"""Render paired clean/occluded tabletop layouts and freeze SAM3 candidate masks."""

import argparse
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts.sam3_local import LocalSam3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "static-grounding"))
from scenes import Replay, Scene, VIEWS, scene_xml

LAYOUTS = (
    ((-.115, -.006), (.115, -.006)),
    ((-.10, .075), (.08, -.06)),
    ((-.07, -.07), (.065, .055)),
    ((-.052, .085), (.019, -.115)),
    ((-.027, -.078), (.041, .087)),
    ((-.015, .110), (.051, -.07)),
    ((-.145, .037), (.008, -.044)),
    ((.008, -.026), (.138, .059)),
    ((-.07, .15), (.025, -.10)),
    ((-.135, -.058), (-.012, .051)),
    ((.034, .132), (.093, -.085)),
    ((-.117, -.024), (.023, -.012)),
    ((-.12, .040), (.04, -.025)),
    ((-.053, .125), (.027, -.060)),
    ((-.042, -.082), (.084, .038)),
    ((-.038, .036), (.089, -.024)),
)
JOINTS = {
    "left": [-.224, -.20, .361, -.535, .232, -.333],
    "right": [.220, -.20, .359, -.532, -.239, .329],
}


def camera_views():
    flange = kin.fk("right", JOINTS["right"])
    pose = [*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])]
    return dict(zip(VIEWS, (sight.head_view(), sight.wrist_view(pose)), strict=True))


def scene_with_layout(index, occluded, wrist):
    root = ET.fromstring(scene_xml("mug", index % 2))
    world = root.find("worldbody")
    for body, (x, y) in zip(world.findall("body"), LAYOUTS[index], strict=True):
        body.set("pos", f"{x} {y} {kin.TABLE_Z}")
    if occluded:
        xy = np.asarray(LAYOUTS[index][index % 2])
        toward_camera = wrist.pos[:2] - xy
        fraction = .26
        center = xy + fraction * toward_camera
        top = (1 - fraction) * (kin.TABLE_Z + .030) + fraction * wrist.pos[2]
        half_height = (top - kin.TABLE_Z) / 2
        angle = np.arctan2(toward_camera[1], toward_camera[0])
        ET.SubElement(
            world, "geom", name="occluder", type="box",
            pos=f"{center[0]} {center[1]} {kin.TABLE_Z + half_height}",
            size=f".008 .054 {half_height}",
            quat=f"{np.cos(angle / 2)} 0 0 {np.sin(angle / 2)}",
            rgba=".35 .40 .47 1",
        )
    return ET.tostring(root, encoding="unicode")


class PairingScene(Scene):
    def __init__(self, xml):
        Replay.__init__(self, "mug", False, xml=xml)
        self.joints = JOINTS
        self.model.vis.quality.offsamples = 0
        self.assessor = mujoco.Renderer(self.model, height=480, width=640)


def visible_labels(scene, camera, view):
    ids, depth = scene.truth_images(camera)
    instances, _ = scene.labels(ids, "rim")
    rows, cols = np.indices(instances.shape)
    world_height = view.pos[2] + view.rays(rows, cols)[..., 2] * depth
    bottom_pixels = [
        int(((instances == index) & (world_height <= kin.TABLE_Z + .012)).sum())
        for index in range(2)
    ]
    return instances, bottom_pixels


def candidates(sam, rgb):
    kept = []
    for candidate in sorted(sam.segment_all(rgb, text_prompt="mug"),
                            key=lambda item: item.score, reverse=True):
        mask = candidate.mask
        if not mask.any():
            continue
        if any((mask & other).sum() / (mask | other).sum() > .55 for other in kept):
            continue
        kept.append(mask)
        if len(kept) == 2:
            break
    return np.stack(kept) if kept else np.empty((0, *rgb.shape[:2]), dtype=bool)


def render(folder, index, occluded, views):
    folder.mkdir(parents=True, exist_ok=True)
    scene = PairingScene(scene_with_layout(index, occluded, views[VIEWS[1]]))
    metadata = {}
    assessor = {}
    try:
        observations = scene.get_obs()["vision"]
        for camera, view in views.items():
            rgb = observations[camera]["color"]
            Image.fromarray(rgb).save(folder / f"{camera}.png")
            assessor[camera], bottom_pixels = visible_labels(scene, camera, view)
            assessor[f"{camera}_bottom_pixels"] = np.asarray(bottom_pixels)
            metadata[camera] = {
                "shape": list(view.shape),
                "intrinsic_matrix": [[view.fx, 0, view.cx], [0, view.fy, view.cy], [0, 0, 1]],
                "extrinsic_matrix": view.pose.tolist(),
            }
    finally:
        scene.close()
    np.savez_compressed(folder / "assessor.npz", **assessor)
    (folder / "cameras.json").write_text(json.dumps(metadata))
    print(folder.name, assessor[f"{VIEWS[1]}_bottom_pixels"].tolist(), flush=True)


def segment(folder, sam):
    masks = {}
    for camera in VIEWS:
        with Image.open(folder / f"{camera}.png") as image:
            masks[camera] = candidates(sam, np.asarray(image))
    np.savez_compressed(folder / "candidates.npz", **masks)
    print(folder.name, [len(masks[camera]) for camera in VIEWS], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "segment"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--sam-weights", default="assets/sam3.pt")
    args = parser.parse_args()
    if args.stage == "render":
        views = camera_views()
        for index in range(len(LAYOUTS)):
            for condition in ("clean", "occluded"):
                render(args.out / f"{index:02d}-{condition}", index,
                       condition == "occluded", views)
    else:
        sam = LocalSam3(checkpoint=args.sam_weights)
        for folder in sorted(args.out.glob("??-*")):
            segment(folder, sam)
