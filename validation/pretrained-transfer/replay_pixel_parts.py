"""Replay policy selections in order and score them against the button cap after association."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from archive import OUT
from pyrualean.hosts.robodojo_sight import head_view
from pyrualean.pixel_parts import PixelParts
from score_contact_localization import cap_rest

root = OUT.parent / "contact-localization-ab/press_by_number-46/on"
destination = OUT.parent / "pixel-part-replay/layout46.json"


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def cap_contains(item, xy):
    import cv2
    from pxr import Usd, UsdGeom, UsdPhysics

    asset = (
        OUT.parents[2]
        / f"RoboDojo/Assets/Object/RoboDojo/Articulation/SpringButton/{item['category_idx']:05}/object.usdz"
    )
    stage = Usd.Stage.Open(str(asset))
    joint = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.PrismaticJoint))
    body = stage.GetPrimAtPath(
        UsdPhysics.PrismaticJoint(joint).GetBody1Rel().GetTargets()[0]
    )
    mesh = next(
        p
        for p in Usd.PrimRange(body)
        if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)
    )
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(mesh)
    vertices = np.array(
        [
            transform.Transform(tuple(map(float, v)))
            for v in UsdGeom.Mesh(mesh).GetPointsAttr().Get()
        ]
    )
    vertices = vertices * item["scale"] + item["default_pos"]
    hull = cv2.convexHull(vertices[:, :2].astype("float32"))
    return cv2.pointPolygonTest(hull, tuple(map(float, xy)), False) >= 0


def main():
    calls = records(root / "calls.jsonl")
    events = records(root / "observation_phases/events.jsonl")
    selections = []
    step = 0
    for c in calls:
        if c["tool"] == "back_project" and c["ok"]:
            k, result = c["kwargs"], c["summary"]
            selections.append(
                (
                    step,
                    SimpleNamespace(
                        camera=k["camera"],
                        pixel=(k["row"], k["col"]),
                        surface=result["surface"],
                        xyz=result["world_xyz"],
                    ),
                )
            )
        step += int(c["stateful"])
    parts = PixelParts()
    actions = []
    for e in events:
        if e["type"] != "precision_execution":
            continue
        while selections and selections[0][0] <= e["source_step"]:
            t, p = selections.pop(0)
            parts.record(p, t)
        ref, association = parts.resolve(e["requested_xyz_m"])
        actions.append(
            dict(
                step=e["source_step"],
                part=ref,
                association=association,
                command=e["commanded_xyz_m"],
                tcp=e["final_xyz_m"],
            )
        )
    # Intent annotated from the executed policy cells 003 through 010, separately from binding.
    intended = ["button0"] * 6 + ["button2"] * 2 + ["button1"] * 4 + ["button2"]
    config = (
        OUT.parents[2]
        / "RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0/press_by_number_46.json"
    )
    items = {
        a["label"]: a
        for a in json.loads(config.read_text())["Articulation"]["SpringButton"]
    }
    for action, label in zip(actions, intended, strict=True):
        action["intended"] = label
        delta = np.subtract(action["tcp"], action["command"]) * 1000
        action["tcp_command_error_mm"] = float(np.linalg.norm(delta))
        action["tcp_above_command_mm"] = float(delta[2])
        ref = action["part"]
        if ref is None:
            continue
        item = items[label]
        assert ref["camera"] == "cam_head" and np.allclose(
            item["default_ori"], [1, 0, 0, 0]
        )
        cap = (
            np.asarray(item["default_pos"])
            + cap_rest(item["category_idx"]) * item["scale"]
        )
        r, c = ref["pixel_rc"]
        xy, valid = head_view().on_plane(np.array([r]), np.array([c]), cap[2])
        assert valid[0]
        action["selected_intended_cap"] = cap_contains(item, xy[0])
        action["pixel_to_cap_center_mm"] = float(1000 * np.linalg.norm(xy[0] - cap[:2]))
        action["estimate_to_cap_center_xy_mm"] = float(
            1000 * np.linalg.norm(ref["xyz_m"][:2] - cap[:2])
        )
        action["estimate_to_pixel_on_cap_mm"] = float(
            1000 * np.linalg.norm(ref["xyz_m"] - np.r_[xy[0], cap[2]])
        )
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(actions, indent=2) + "\n")
    print(
        len(actions),
        [
            (
                x["part"]["pixel_rc"],
                round(x["pixel_to_cap_center_mm"], 1),
                round(x["estimate_to_pixel_on_cap_mm"], 1),
                round(x["tcp_command_error_mm"], 1),
            )
            for x in actions
        ],
    )


if __name__ == "__main__":
    main()
