"""Object-conditioned OpenVL crop and part measurement for the fusion executor."""

import base64
import io
import os

import cv2
import numpy as np
from openvlharness.services.tools.image_utils import coerce_xyxy
from openvlharness.services.tools.zoom_in_image_by_bbox.tool import Zoom_In_Tool
from PIL import Image

from .hosts import robodojo_tools as tools
from .mast3r_auto_v36 import meta
from .molmo_point import load_model, predict
from .part_geometry import native_point, stereo_point


def crop_image(original, point, zoom):
    w, h = original.size
    row, col = point
    x, y = 1000 * col / w, 1000 * row / h
    # Fixed before evaluation: 32% of image width and 40% of height after padding.
    box = [max(0, x - 110), max(0, y - 150), min(1000, x + 110), min(1000, y + 150)]
    padded = [box[0] - 50, box[1] - 50, box[2] + 50, box[3] + 50]
    bounds = coerce_xyxy(padded, w, h, "normalized_xyxy")
    buffer = io.BytesIO()
    original.save(buffer, format="PNG")
    result = zoom.execute(
        image_base64=base64.b64encode(buffer.getvalue()).decode(), coords=box, padding=50
    )
    image = Image.open(io.BytesIO(base64.b64decode(result["cropped_image_base64"]))).convert("RGB")
    return image, bounds


class FrozenObservation:
    def __init__(self, observation, step):
        self.observation = observation
        self.step = step

    def get_obs(self):
        return self.observation

    def get_status(self):
        return {"step": self.step}


def install(kit, harness, weights):
    from .phase_tools import supported

    if not supported(kit.robo):
        raise ValueError("Part grounding requires the native RGB-only robot")
    primitives = kit.robo._backend.toolkit._primitives
    zoom = Zoom_In_Tool()
    model = None

    def locate_part(instance, part, *, object_name="object", wrist="cam_right_wrist"):
        """Locate a visible part of a described object in robot world coordinates."""
        nonlocal model
        if wrist not in ("cam_left_wrist", "cam_right_wrist"):
            raise ValueError("Choose a wrist camera")
        if not all(isinstance(s, str) and s.strip() for s in (instance, part, object_name)):
            raise ValueError("Provide both an instance description and a visible part")
        env = primitives.env
        step = env.get_status()["step"]
        obs = tools._obs(primitives)
        state = tools._shown(obs)
        cameras = ("cam_head", wrist)
        images = [
            Image.fromarray(np.asarray(obs["vision"][c]["color"])[..., :3].copy()) for c in cameras
        ]
        views = [tools._view(c, state) for c in cameras]
        if model is None:
            model = load_model(weights, low_vram=os.environ.get("PYRUA_MOLMO_LOW_VRAM") == "1")
        centers = predict(*model, images, instance)["rc"]
        boxes, crops, indices = [], [], []
        for idx, center in enumerate(centers):
            if center is not None:
                image, bounds = crop_image(images[idx], center, zoom)
                indices.append(idx)
                crops.append(image)
                boxes.append(bounds)
        points = [None, None]
        if crops:
            local = predict(
                *model, crops, f"the {part} of the {object_name} nearest the center of the image"
            )
            for idx, box, point in zip(indices, boxes, local["rc"], strict=True):
                if point is not None:
                    points[idx] = [point[0] + box[1], point[1] + box[0]]
        xyz, stereo_status = None, "missing_part_pixel"
        if all(point is not None for point in points):
            grays = [cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY) for im in images]
            xyz, stereo_status = stereo_point(list(map(meta, views)), views, grays, *points)
        branch = "stereo" if xyz is not None else "unavailable"
        if xyz is None and points[0] is not None:
            frozen = FrozenObservation(
                {
                    **obs,
                    "vision": {
                        c: {"color": np.asarray(im)} for c, im in zip(cameras, images, strict=True)
                    },
                },
                step,
            )
            xyz, status = native_point(frozen, primitives.sam3_client, centers[0], points[0])
            branch = "locate" if xyz is not None else status
        if env.get_status()["step"] != step:
            xyz, branch = None, "stale_observation"
        result = dict(
            source=branch,
            xyz_m=None if xyz is None else xyz.tolist(),
            stereo_status=stereo_status,
            source_step=step,
            cameras=cameras,
            instance_rc=centers,
            part_rc=points,
        )
        harness._log("locate_part", instance=instance, part=part, **result)
        return result

    kit._globals["locate_part"] = locate_part
    kit.robo.locate_part = locate_part
    original_prompt = harness.prompt
    harness.prompt = lambda: (
        original_prompt()
        + (
            "\nFor a task-relevant visible object part, use print(locate_part(instance, part, object_name='mug', wrist='cam_right_wrist')) "
            "before acting on its position. Set object_name to the object category. Describe the instance and name a visible material surface. "
            "The result xyz_m is a surface point in metres at source_step; reobserve after movement. "
            "Check instance identity, and distinguish a handle surface from the empty opening. "
            "Use ordinary locate for whole-object pose and grasp orientation."
        )
    )
