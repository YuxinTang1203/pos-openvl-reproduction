#!/usr/bin/env python3
"""Run the layout-0 RGB-only oracle with the reproduction package's Python.

The five features and the camera observations are fixed for this experiment.
The layout and asset dimensions are read only for the reference comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.mast3r_geometry import triangulate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EPISODE = ROOT / (
    "pos-openvl-reproduction/logs/robodojo-fusion-20261114/completed/12-A-l0-r1"
)
ASSETS = ROOT / "RoboDojo/Assets"
LAYOUT = ASSETS / "Eval_Layout/RoboDojo/arx_x5/0/insert_tubes_0.json"
RACK_METADATA = ASSETS / "Object/RoboDojo/Geometry/test_tube_slot/00000/metadata.json"
FRAMES = {
    "head": "001_cam_head.png",
    "left": "002_cam_left_wrist.png",
    "right": "003_cam_right_wrist.png",
}

# Hand annotations in the original RGB images, before layout comparison.
# Tube points are estimates of the centre of the narrow end. The head sees
# the foreshortened contour, whereas the wrist sees the small end face.
# Rack points are manual centres and seeds for the optional rim refinement.
TIPS = (
    ("tube1", "left", (240.5, 198.0), (392.0, 389.0)),
    ("tube2", "right", (239.4, 494.6), (388.5, 439.2)),
)
HOLES = (
    ("rear_left", 9, "left", (177, 286), (215, 590)),
    ("rear_right", 5, "right", (172, 351), (206, 55)),
    ("front_right", 2, "right", (184, 353), (225, 34)),
)

# Initial TCP positions in cell 1 of PUBLIC-STDOUT-EXTRACT.json. The same
# printed row reports pitch=-0.0, yaw=0.02, roll=-0.0 degrees for both arms.
INITIAL_TCP = {
    "left": (-0.29957286915003756, -0.20729987567387193, 0.9215000306075757),
    "right": (0.30042715469182035, -0.20729987567387193, 0.9215000306075757),
}
INITIAL_ANGLES_DEG = (0.0, 0.02, 0.0)


def camera_metadata():
    views = {"head": sight.head_view()}
    rotation = kin.orientation(*INITIAL_ANGLES_DEG)
    for camera, tcp in INITIAL_TCP.items():
        wrist_xyz = np.asarray(tcp) - kin.TCP_OFFSET * rotation[:, 0]
        views[camera] = sight.wrist_view([*wrist_xyz, *kin.quat_wxyz(rotation)])
    metadata = {
        name: {
            "shape": list(view.shape),
            "extrinsic_matrix": view.pose.tolist(),
            "intrinsic_matrix": [
                [view.fx, 0, view.cx],
                [0, view.fy, view.cy],
                [0, 0, 1],
            ],
        }
        for name, view in views.items()
    }
    return views, metadata


def refine_rim(image, view, seed, half_size):
    """Estimate the projection of a horizontal circle centre from its rim."""
    row, col = seed
    dy, dx = half_size
    origin = np.array([row - dy, col - dx])
    patch = image[row - dy:row + dy + 1, col - dx:col + dx + 1].astype(int)
    red, green, blue = patch.transpose(2, 0, 1)
    top_face = (green >= 170) & (green > red + 14) & (blue > red + 22)
    _, labels = cv2.connectedComponents((~top_face).astype("uint8"), connectivity=4)
    label = labels[dy, dx]
    rim = (labels == label).astype("uint8")
    if not label or rim[0].any() or rim[-1].any() or rim[:, 0].any() or rim[:, -1].any():
        raise ValueError("The seeded opening must be enclosed within the crop")
    contours, _ = cv2.findContours(rim, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pixels = contours[0][:, 0, ::-1] + origin

    # Any horizontal plane in front of the camera gives the same projected
    # centre in the exact pinhole case. TABLE_Z is a rectification plane,
    # not the hole height. Each view fits an independent free radius.
    xy, forward = view.on_plane(*pixels.T, kin.TABLE_Z)
    if not forward.all():
        raise ValueError("Rim rays must meet the rectification plane in front of camera")
    spread = np.linalg.norm(xy - xy.mean(axis=0), axis=1)

    def residual(circle):
        return np.linalg.norm(xy - circle[:2], axis=1) - circle[2]

    circle = least_squares(
        residual, [*xy.mean(axis=0), np.median(spread)], loss="soft_l1", f_scale=0.001
    ).x
    row, col, _ = view.project(np.array([[*circle[:2], kin.TABLE_Z]]))
    return np.array([row[0], col[0]]), pixels


def world_reference(record, local):
    return np.asarray(record["default_pos"]) + (
        kin.rot_from_quat(record["default_ori"]) @ (np.asarray(local) * record["scale"])
    )


def measure(metadata, side, head_rc, wrist_rc, reference, rng):
    pixels = np.array([head_rc, wrist_rc], dtype=float)
    out = triangulate(
        metadata["head"], metadata[side], pixels[:1], pixels[1:], max_reprojection_px=2.0
    )
    point = out["xyz_m"][0]
    delta = (point - reference) * 1000
    jittered = pixels + rng.normal(0, 1, size=(20_000, 2, 2))
    jitter_result = triangulate(
        metadata["head"], metadata[side], jittered[:, 0], jittered[:, 1]
    )
    displacement = 1000 * np.linalg.norm(jitter_result["xyz_m"] - point, axis=1)
    return {
        "pixels_rc": pixels.tolist(),
        "estimate_xyz_m": point.tolist(),
        "reference_xyz_m": reference.tolist(),
        "delta_xyz_mm": delta.tolist(),
        "horizontal_error_mm": float(np.linalg.norm(delta[:2])),
        "distance_to_reference_mm": float(np.linalg.norm(delta)),
        "accepted": bool(out["accepted"][0]),
        "parallax_deg": float(out["parallax_deg"][0]),
        "ray_gap_mm": float(out["ray_gap_m"][0] * 1000),
        "reprojection_px_head_wrist": out["reprojection_px"][0].tolist(),
        "one_px_jitter_p95_3d_displacement_mm": float(np.percentile(displacement, 95)),
    }


def draw_panel(sheet, origin, image, centre, label, *, refined=None, rim=None):
    row, col = np.rint(centre).astype(int)
    height, width, zoom = 56, 82, 4
    top = int(np.clip(row - height // 2, 0, image.shape[0] - height))
    left = int(np.clip(col - width // 2, 0, image.shape[1] - width))
    crop = Image.fromarray(image[top:top + height, left:left + width]).resize(
        (zoom * width, zoom * height), Image.Resampling.NEAREST
    )
    draw = ImageDraw.Draw(crop)

    def xy(rc):
        return ((rc[1] - left + 0.5) * zoom, (rc[0] - top + 0.5) * zoom)

    if rim is not None:
        draw.line([xy(p) for p in np.vstack([rim, rim[:1]])], fill="#00dbf5", width=1)
    x, y = xy(centre)
    draw.line((x - 8, y, x + 8, y), fill="#ff453a", width=2)
    draw.line((x, y - 8, x, y + 8), fill="#ff453a", width=2)
    if refined is not None:
        x, y = xy(refined)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="#00dbf5", width=2)
    sheet.paste(crop, (origin[0], origin[1] + 20))
    ImageDraw.Draw(sheet).text(origin, label, fill="#111827")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paths = {name: EPISODE / "delivered-images" / file for name, file in FRAMES.items()}
    images = {name: np.array(Image.open(path).convert("RGB")) for name, path in paths.items()}
    views, metadata = camera_metadata()
    if any(image.shape[:2] != views[name].shape for name, image in images.items()):
        raise ValueError("RGB dimensions differ from the public camera calibration")

    layout_bytes = LAYOUT.read_bytes()
    layout = json.loads(layout_bytes)
    rack = layout["Geometry"]["test_tube_slot"][0]
    supports = json.loads(RACK_METADATA.read_text())["passive"]["support"]
    tubes = {tube["label"]: tube for tube in layout["Rigid"]["test_tube"]}
    rng = np.random.default_rng(0)
    results = {}
    sheet = Image.new("RGB", (672, 1270), "#ffffff")
    for index, (name, side, head, wrist) in enumerate(TIPS):
        # The narrow face is centred at local [0,0,0] in the visual mesh's
        # authored coordinates, after simulator root pose assignment.
        reference = world_reference(tubes[name], [0, 0, 0])
        results[name] = {
            "wrist": side,
            "reference_kind": "nominal saved layout pose; settled pose unavailable",
            "manual": measure(metadata, side, head, wrist, reference, rng),
        }
        draw_panel(sheet, (0, index * 254), images["head"], head, f"{name} · head")
        draw_panel(sheet, (340, index * 254), images[side], wrist, f"{name} · {side} wrist")

    for index, (name, slot, side, head, wrist) in enumerate(HOLES, start=len(TIPS)):
        x, y = supports[f"test_tube_slot/{slot}"]["center"][0][:2]
        # Rim mesh top is local z=+0.030 m. The support metadata is at
        # z=+0.028 m, below the visible surface being annotated.
        reference = world_reference(rack, [x, y, 0.030])
        head_fit, head_rim = refine_rim(images["head"], views["head"], head, (8, 10))
        wrist_fit, wrist_rim = refine_rim(images[side], views[side], wrist, (14, 28))
        results[name] = {
            "wrist": side,
            "reference_kind": "static layout pose and CAD top rim",
            "manual": measure(metadata, side, head, wrist, reference, rng),
            "rim_fit": measure(metadata, side, head_fit, wrist_fit, reference, rng),
        }
        draw_panel(sheet, (0, index * 254), images["head"], head, f"{name} · head",
                   refined=head_fit, rim=head_rim)
        draw_panel(sheet, (340, index * 254), images[side], wrist, f"{name} · {side} wrist",
                   refined=wrist_fit, rim=wrist_rim)

    provenance = {
        "episode": EPISODE.name,
        "native_step": 0,
        "layout": str(LAYOUT.relative_to(ROOT)),
        "layout_sha256": hashlib.sha256(layout_bytes).hexdigest(),
        "rgb_file_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()
        },
        "pixel_order": "row, col in original RGB",
        "camera_metadata": metadata,
        "wrist_initial_tcp_xyz_m": INITIAL_TCP,
        "wrist_initial_pitch_yaw_roll_deg": INITIAL_ANGLES_DEG,
        "triangulation_thresholds": {"max_reprojection_px": 2.0, "min_parallax_deg": 1.5},
        "jitter": "Independent Gaussian noise σ=1 px per coordinate, 20,000 samples. "
                  "Uses finite triangulations without acceptance filtering. "
                  "Excludes calibration, timing, annotation bias and reference uncertainty.",
        "historical_rack_top_only_m": 0.7891,
    }
    (args.out / "results.json").write_text(
        json.dumps({"provenance": provenance, "features": results}, indent=2) + "\n"
    )
    sheet.save(args.out / "annotations.png")


if __name__ == "__main__":
    main()
