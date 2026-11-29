"""Fixed tabletop scenes. Only the scorer reads MuJoCo IDs and metric depth."""

import itertools
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multiview-perception"))
from compare import CAMERAS, Replay, model_xml

OBJECTS = {
    "mug": ("handle", "rim"),
    "pitcher": ("handle", "rim"),
    "drawer": ("handle", "front"),
}
VIEWS = (CAMERAS[0], CAMERAS[2])


def add_instance(body, kind, i):
    counts = {}

    def geom(part, shape, color=".77 .24 .12 1", **kwargs):
        counts[part] = counts.get(part, 0) + 1
        ET.SubElement(
            body,
            "geom",
            name=f"object_{i}_{part}_{counts[part]}",
            type=shape,
            rgba=color,
            **kwargs,
        )

    if kind == "drawer":
        geom(
            "body",
            "box",
            pos="0 .012 .056",
            size=".068 .043 .056",
            color=".50 .38 .24 1",
        )
        geom("front", "box", pos="0 -.034 .058", size=".064 .005 .050")
        for x0 in (-0.038, 0.038):
            geom(
                "handle",
                "capsule",
                fromto=f"{x0} -.04 .066 {x0} -.062 .066",
                size=".007",
            )
        geom(
            "handle",
            "capsule",
            fromto="-.038 -.062 .066 .038 -.062 .066",
            size=".008",
        )
    else:
        pitcher = kind == "pitcher"
        radius, height = (0.050, 0.133) if pitcher else (0.042, 0.083)
        geom("body", "cylinder", pos="0 0 .004", size=f"{radius} .004")
        count = 32
        for j in range(count):
            angle = j * 2 * np.pi / count
            px, py = radius * np.array([np.cos(angle), np.sin(angle)])
            for part, z, dz in [
                ("body", height / 2, height / 2),
                ("rim", height + 0.003, 0.003),
            ]:
                geom(
                    part,
                    "box",
                    pos=f"{px} {py} {z}",
                    euler=f"0 0 {angle}",
                    size=f".003 {radius * np.tan(np.pi / count) * 1.04} {dz}",
                )
        # A squared loop on the near side. Its centre is genuinely empty.
        direction = np.array([0.77, -0.64])
        points = [
            (radius, height * 0.78),
            (radius + 0.027, height * 0.77),
            (radius + 0.033, height * 0.38),
            (radius, height * 0.27),
        ]
        for (r1, z1), (r2, z2) in itertools.pairwise(points):
            a, b = direction * r1, direction * r2
            geom(
                "handle",
                "capsule",
                fromto=f"{a[0]} {a[1]} {z1} {b[0]} {b[1]} {z2}",
                size=".0065",
            )
        if pitcher:
            geom(
                "spout",
                "ellipsoid",
                pos=f"{-radius} 0 {height - 0.003}",
                size=".017 .018 .007",
            )


def scene_xml(kind, layout):
    root = ET.fromstring(model_xml("box", False))
    world = root.find("worldbody")
    for old in world.findall("body"):
        world.remove(old)
    # Keep the instances fixed; move only the reference box in the paired layout.
    ET.SubElement(
        world,
        "geom",
        type="box",
        pos=f"{(-0.115, 0.115)[layout]} .132 .793",
        size=".032 .026 .028",
        rgba=".1 .44 .75 1",
    )
    for i, x in enumerate((-0.115, 0.115)):
        body = ET.SubElement(world, "body", pos=f"{x} -.006 .765")
        add_instance(body, kind, i)
    return ET.tostring(root, encoding="unicode")


class Scene(Replay):
    def __init__(self, kind, layout):
        super().__init__(kind, bool(layout), xml=scene_xml(kind, layout))
        self.joints["left"] = [-0.224, -0.20, 0.361, -0.535, 0.232, -0.333]
        self.joints["right"] = [0.220, -0.20, 0.359, -0.532, -0.239, 0.329]

        # Multisample averaging of segmentation colours can invent geom IDs at edges.
        # A separate single-sample context keeps RGB input identical to the native renderer.
        samples = self.model.vis.quality.offsamples
        self.model.vis.quality.offsamples = 0
        try:
            self.assessor = mujoco.Renderer(self.model, height=480, width=640)
        finally:
            self.model.vis.quality.offsamples = samples

    def close(self):
        self.assessor.close()
        self.renderer.close()

    def truth_images(self, camera):
        self.assessor.update_scene(self.data, camera=camera)
        self.assessor.enable_segmentation_rendering()
        rendered = self.assessor.render().copy()
        self.assessor.disable_segmentation_rendering()
        ids = np.where(
            rendered[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, rendered[..., 0], -1
        )
        self.assessor.enable_depth_rendering()
        depth = self.assessor.render().copy()
        self.assessor.disable_depth_rendering()
        return ids, depth

    def labels(self, ids, part):
        names = [self.model.geom(i).name or "" for i in range(self.model.ngeom)]
        instance = np.full(ids.shape, -1, np.int8)
        parts = np.zeros(ids.shape, bool)
        for idx in (0, 1):
            prefix = f"object_{idx}_"
            instance[
                np.isin(ids, [i for i, n in enumerate(names) if n.startswith(prefix)])
            ] = idx
            parts |= np.isin(
                ids,
                [i for i, n in enumerate(names) if n.startswith(prefix + part + "_")],
            )
        return instance, parts


def tasks(kind, layout):
    for relation, target in [("closer to", layout), ("farther from", 1 - layout)]:
        for part in OBJECTS[kind]:
            instance = f"the {kind} {relation} the blue box"
            yield {
                "part": part,
                "instance": instance,
                "query": f"the {part} of {instance}",
                "target": target,
            }
