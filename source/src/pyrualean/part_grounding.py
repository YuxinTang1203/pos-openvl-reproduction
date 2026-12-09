"""Object-conditioned OpenVL crop and part measurement for the fusion executor."""

import base64
import hashlib
import io
import os
from pathlib import Path

import cv2
import numpy as np
from openvlharness.services.tools.image_utils import coerce_xyxy
from openvlharness.services.tools.zoom_in_image_by_bbox.tool import Zoom_In_Tool
from PIL import Image

from .dinov2_cube import Dinov2CubeLocator, unknown
from .dinov2_features import Dinov2Features
from .hosts import robodojo_tools as tools
from .mast3r_auto_v36 import meta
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


def install(kit, harness, weights=None, *, dinov2_assets=None, dinov2_device='cpu', generic_perception=False,
            correspondence_backend='legacy'):
    from .phase_tools import supported

    if not supported(kit.robo):
        raise ValueError("Part grounding requires the native RGB-only robot")
    primitives = kit.robo._backend.toolkit._primitives
    zoom = Zoom_In_Tool() if weights is not None else None
    model = None
    if correspondence_backend not in ('legacy', 'roma') or correspondence_backend == 'roma' and not generic_perception:
        raise ValueError('RoMa requires the generic perception path')
    features = (Dinov2Features(Path(dinov2_assets), device=dinov2_device)
                if dinov2_assets is not None and correspondence_backend == 'legacy' else None)
    cube_locator = Dinov2CubeLocator(Path(dinov2_assets), device=dinov2_device, features=features) if features is not None else None
    adapter = getattr(kit, "evidence_adapter", None)
    if cube_locator is not None and not callable(getattr(adapter, "_current_candidate", None)):
        raise ValueError("DINOv2 part grounding requires the OpenVL grounding adapter")

    def measure_cube_top(binding_id, candidate_number, source, mask, selected_rgb, wrist, trigger):
        env = primitives.env
        step = source.get("source_step")
        if step is None:
            step = env.get_status()["step"]
        obs = tools._obs(primitives)
        state = tools._shown(obs)
        cameras = ("cam_head", wrist)
        views = [tools._view(camera, state) for camera in cameras]
        frames = [tools._camera(obs, camera) for camera in cameras]
        estimate = unknown("missing_calibrated_rgb_pair")
        if all(view is not None and frame is not None and frame.get("color") is not None
               for view, frame in zip(views, frames, strict=True)):
            rgb = [np.asarray(frame["color"])[..., :3].copy() for frame in frames]
            if env.get_status()["step"] != step or not np.array_equal(selected_rgb, rgb[0]):
                estimate = unknown("stale_observation")
            elif all(im.shape == (*view.shape, 3) and im.dtype == np.uint8
                     for im, view in zip(rgb, views, strict=True)):
                try:
                    estimate = cube_locator.locate(views, rgb, mask)
                except (OSError, ImportError, RuntimeError, ValueError) as exc:
                    harness._log("locate_part_dinov2_error", source_step=step, error=str(exc))
                    estimate = unknown("cube_top_perception_unavailable")
        if env.get_status()["step"] != step:
            estimate = unknown("stale_observation")
        accepted = estimate["status"] == "ok"
        result = dict(
            source="dinov2_epipolar" if accepted else "unavailable",
            status=estimate["status"],
            xyz_m=estimate["xyz_m"],
            stereo_status="accepted" if accepted else estimate["reason"],
            source_step=step,
            source_image_id=source["image_id"],
            binding_id=binding_id,
            candidate_number=candidate_number,
            trigger=trigger,
            mask_sha256=hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest(),
            cameras=cameras,
            part_rc=[estimate.get("source_rc"), estimate.get("wrist_rc")],
            dinov2=estimate,
        )
        harness._log("locate_candidate_part", **result)
        return result

    def locate_candidate_part(binding_id, candidate_number, *, wrist="cam_left_wrist"):
        """Locate the top-face center of a current selected upright cube in world metres."""
        if wrist not in ("cam_left_wrist", "cam_right_wrist"):
            raise ValueError("Choose a wrist camera")
        source, _, mask, selected_rgb = adapter._current_candidate(binding_id, candidate_number)
        if source["camera"] != "cam_head":
            raise ValueError("Cube top localization requires a candidate grounded in cam_head")
        return measure_cube_top(binding_id, candidate_number, source, mask, selected_rgb, wrist, "explicit")

    def refine_selected_cube(binding_id, candidate_number, source, mask, selected_rgb, sight):
        if generic_perception:
            return None
        if source["camera"] != "cam_head" or sight.center_xyz is None or sight.height_m is None:
            return None
        length, width = sight.length_m, sight.width_m
        if (length is None or width is None or not .022 <= width <= length <= .047
                or width < .7 * length or not .024 <= sight.height_m <= .084):
            return None
        wrist = "cam_left_wrist" if sight.center_xyz[0] < 0 else "cam_right_wrist"
        return measure_cube_top(binding_id, candidate_number, source, mask, selected_rgb, wrist, "locate_candidate")

    def locate_part(
        instance, part, *, object_name="object", wrist="cam_right_wrist", geometry=None
    ):
        """Locate a visible part of a described object in robot world coordinates."""
        nonlocal model
        if wrist not in ("cam_left_wrist", "cam_right_wrist"):
            raise ValueError("Choose a wrist camera")
        if not all(isinstance(s, str) and s.strip() for s in (instance, part, object_name)):
            raise ValueError("Provide both an instance description and a visible part")
        if geometry is not None:
            raise ValueError("For a cube top, use locate_candidate_part with a current OpenVL candidate")
        from .molmo_point import load_model, predict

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

    if weights is not None:
        kit._globals["locate_part"] = locate_part
        kit.robo.locate_part = locate_part
    if cube_locator is not None:
        kit._globals["locate_candidate_part"] = locate_candidate_part
        kit.robo.locate_candidate_part = locate_candidate_part
        adapter.selected_part_locator = refine_selected_cube
        from .visible_correspondence import VisibleMatcher
        primitives.visible_matcher = VisibleMatcher(features)
        harness.visible_matcher = primitives.visible_matcher
    if generic_perception and cube_locator is not None:
        harness.provenance['visible_correspondence'] = {
            'backend': 'shared_frozen_dinov2', 'scope': 'associated_visible_material',
            'category_rules': False, 'cube_auto_refinement': False,
            'acceptance': 'mask + epipolar + texture uniqueness + roundtrip + triangulation'}
    if correspondence_backend == 'roma':
        from .roma_correspondence import RoMaMatcher
        primitives.visible_matcher = RoMaMatcher(device=dinov2_device,cropped=None,align_roll=True)
        harness.visible_matcher = primitives.visible_matcher
        harness.provenance['visible_correspondence'] = {
            'backend': 'official_roma_indoor_dinov2', 'scope': 'associated_visible_material',
            'category_rules': False, 'cube_auto_refinement': False,
            'acceptance': 'mask + confidence + roundtrip + calibrated point triangulation',
            'preprocessing': 'calibrated quarter-turn alignment; contextual crops for rotated pairs; original-pixel geometry'}
    original_prompt = harness.prompt
    harness.prompt = lambda: (
        original_prompt()
        + (
            "\nFor a task-relevant visible object part, use print(locate_part(instance, part, object_name='mug', wrist='cam_right_wrist')) "
            "before acting on its position. Set object_name to the object category. Describe the instance and name a visible material surface. "
            "The result xyz_m is a surface point in metres at source_step; reobserve after movement. "
            "Check instance identity, and distinguish a handle surface from the empty opening. "
            "Use ordinary locate for whole-object pose and grasp orientation."
            if weights is not None else ""
        )
        + (
            "\nFor 30–40 mm upright cube grasps or stacking, ground the relevant cube in cam_head with OpenVL "
            "and call robo.locate_candidate(binding_id, candidate_number) with its numbered mask. "
            "Read sight.cube_top for the DINOv2 refinement alongside whole-object size and grasp orientation. "
            "To request a different wrist, call robo.locate_candidate_part with that same current selection. "
            "Use an accepted xyz_m for the visible top center; "
            "on unknown, reacquire the selected cube from a better synchronized view if the point is needed. "
            "An old binding must be reacquired after motion."
            if cube_locator is not None and not generic_perception else ""
        )
    )
