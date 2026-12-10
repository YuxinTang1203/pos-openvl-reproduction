"""Connect native RoboDojo observations and OpenVL to upstream HexaShell vision."""

from __future__ import annotations

from collections import OrderedDict
import json
from threading import Lock
from time import perf_counter

import numpy as np

from hexashell.errors import Refused
from hexashell.robot.host import RobotHost
from hexashell.state import CAMERA_KEYS, STATUS_KEY, parse_obs
from hexashell.vision.cameras import cameras_for, check_cam
from hexashell.vision.sam3_client import Sam3Client, Sam3Error, image_id
from hexashell.vision.scene import Scene, views_of

from . import robodojo_sight as sight
from . import robodojo_tools as tools
from .sam3_local import Segmented


class SharedMasks:
    """Adaptive-only cache shared by OpenVL and upstream Scene's segmentation calls."""

    def __init__(self, client, step, log, limit):
        self.client, self.step, self.log, self.limit = client, step, log, limit
        self.cache, self.calls, self.lock = OrderedDict(), 0, Lock()

    def __getattr__(self, name):
        return getattr(self.client, name)

    def segment(self, image, *, min_score=0., max_masks=8, **prompt):
        if prompt.get("text") is not None:
            prompt["text"] = " ".join(prompt["text"].strip().split())
        step = self.step()
        key = (step, image_id(image), json.dumps(prompt, sort_keys=True))
        with self.lock:
            entry = self.cache.get(key)
            hit = entry is not None and entry[0] >= max_masks
            start = perf_counter()
            if not hit:
                if self.calls >= self.limit:
                    raise Sam3Error("adaptive SAM3 episode budget exhausted")
                self.calls += 1
                cap = max(16, max_masks) if prompt.get("text") else max(8, max_masks)
                try:
                    masks = self.client.segment(image, min_score=0., max_masks=cap, **prompt)
                except Sam3Error as exc:
                    self.log(dict(kind="adaptive_sam3", step=step, cache_hit=False, calls=self.calls,
                                  status="error", error_type=type(exc).__name__, seconds=perf_counter()-start))
                    raise
                self.cache[key] = (cap, masks)
            self.cache.move_to_end(key)
            while len(self.cache) > 48:
                self.cache.popitem(last=False)
            self.log(dict(kind="adaptive_sam3", step=step, rgb_id=key[1], cache_hit=hit,
                          calls=self.calls, seconds=perf_counter()-start))
            return [mask for mask in self.cache[key][1] if mask.score >= min_score][:max_masks]


class Segmenter:
    """Present the upstream SAM3 results in the format OpenVL consumes."""

    model_id = "sam3-image-hexashell-upstream"

    def __init__(self, client):
        self.client = client

    def segment_all(self, image, *, text_prompt, min_score=0.2):
        return self._segment(image, min_score=min_score, text=text_prompt)

    def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
        prompt = {"text": text_prompt} if point is None else {"points": [(point[1], point[0])]}
        matches = self._segment(image, min_score=min_score, max_masks=1, **prompt)
        return matches[0] if matches else Segmented(False, reason="HexaShell SAM3 returned no mask")

    def _segment(self, image, **prompt):
        try:
            masks = self.client.segment(image, **prompt)
        except Sam3Error as exc:
            raise RuntimeError(f"HexaShell SAM3: {exc}") from exc
        return [Segmented(True, m.score, [m.box[0], m.box[1], m.box[2] + 1, m.box[3] + 1], m.mask)
                for m in masks]


class _Scene(Scene):
    view_pose = None
    last_shape = None
    retain_shape = False

    def _thing(self, target, shape, *args, **kwargs):
        if self.retain_shape and kwargs.get("remember"):
            self.last_shape = shape
        return super()._thing(target, shape, *args, **kwargs)

    def look_command(self, arm, point, got):
        # The original scene chooses the pose. PoS can execute it through its normal movement tool.
        xyz = [round(float(v), 3) for v in point]
        self.view_pose = dict(arm=arm, xyz=xyz, pitch=got[2], yaw=0, roll=0)
        return f"robo.move_to({xyz}, arm={arm!r}, pitch={got[2]}, yaw=0, roll=0)"


def _snapshot(obs, status):
    step = int(status["step"])
    info = {STATUS_KEY: {**status, "pictures_behind": 0}}
    snap = parse_obs({**obs, "additional_info": info}, step)
    if obs.get("image_state"):
        snap.pictured_arms = parse_obs({"state": tools._shown(obs)}, step).arms
    return snap


def _result(thing, base=None):
    out = dict(base or {}, found=thing.found, geometry_source="hexashell", views=len(thing.views),
               instance_id=str(thing.id) if thing.id else None, camera_views=list(thing.views),
               error_estimate_mm=thing.err_mm, source_step=thing.step, label=thing.label)
    if not thing.found:
        return {**out, "geometry_error": thing.why_missing}
    length, width, height = thing.size
    yaw = thing.grip_yaw
    return dict(out, center_xyz=thing.center_xyz, top_z=thing.top, height_m=height,
                length_m=length, width_m=width, grasp_yaw=yaw,
                long_axis_deg=((yaw % 180) - 90) if yaw is not None else None,
                height_guess=thing.warning, support=thing.on, notes=list(thing.notes))


class HexaShellPerception:
    def __init__(self, toolkit, url, obs):
        self.primitives = toolkit._primitives
        self.event_file = toolkit.state.root.parent / "hexashell-perception.jsonl"
        self.view_poses = {}
        self.adaptive = None
        client = Sam3Client(url)
        try:
            self.scene = _Scene(url, client=client, log=self.log)
            self.host = RobotHost(None, _snapshot(obs, toolkit._status()), scene=self.scene)
        except BaseException:
            client.close()
            raise
        self.segmenter = Segmenter(client)
        self.primitives.sam3_client = self.segmenter
        self.primitives.multiview_provider = self
        toolkit._tools.update(hexashell_remeasure=self.remeasure, hexashell_things=self.things,
                              hexashell_to_world=self.project, hexashell_view_pose=self.view_pose)

    def enable_adaptive(self, adaptive):
        self.adaptive = adaptive
        self.scene.retain_shape = True
        self.scene.sam = self.segmenter.client = SharedMasks(
            self.scene.sam, adaptive.step, self.log, adaptive.options.max_sam3_calls)

    def log(self, event):
        with self.event_file.open("a") as out:
            out.write(json.dumps(event) + "\n")

    def camera_metadata(self):
        cameras = cameras_for(self.host.snap)
        return {name: dict(shape=list(self.host.snap.images[key].shape),
                           intrinsic_matrix=cameras[key].matrix().tolist(),
                           extrinsic_matrix=cameras[key].pose.tolist())
                for name, key in CAMERA_KEYS.items() if key in self.host.snap.images}

    def sync(self, obs):
        """Supply public camera/hand state; upstream owns localization and carried-object memory."""
        driver = self.host.driver
        status = self.primitives.env.get_status()
        if status["step"] == self.host.snap.step:
            return
        before = {arm: (driver.squeezing(arm), driver.holding(arm), driver.grasp_pose(arm))
                  for arm in self.host.rig.arms}
        snap = _snapshot(obs, status)
        self.host.snap = driver.now = snap
        self.host.shown = dict.fromkeys(snap.images, snap)
        for arm in self.host.rig.arms:
            driver.grip_goal[arm] = tools._keep(self.primitives, obs["state"], arm)
            squeezed, held, tcp = before[arm]
            if squeezed and not driver.squeezing(arm):
                self.scene.released(tcp, arm)
            elif held is True and driver.holding(arm) is not True:
                self.scene.released(driver.grasp_pose(arm), arm)
            elif held is not True and driver.holding(arm) is True:
                self.scene.grasped(driver.grasp_pose(arm), arm)

    def locate(self, primitives, obs, camera, mask, base):
        self.sync(obs)
        try:
            view = self.scene.view(check_cam(camera))
            binding = None
            if self.adaptive is not None:
                binding = self.adaptive.mask_binding(camera, mask, base.get("text_prompt"))
                cached = self.adaptive.cached_measurement(binding)
                if cached is not None:
                    return {**base, **cached}
            text = base.get("text_prompt")
            source = self.scene.register(view, mask, text or "selected OpenVL mask", base["score"],
                                         {"text": text} if text else {})
            return self._measure(source, base, binding=binding)
        except Refused as exc:
            return {**base, "found": False, "geometry_source": "hexashell", "geometry_error": str(exc)} if (
                self.adaptive is not None) else {**base, "geometry_source": "hexashell", "geometry_error": str(exc)}

    def remeasure(self, instance_id):
        self.sync(tools._obs(self.primitives))
        thing = self._thing(instance_id)
        if thing is None:
            return {"error": f"Unknown HexaShell instance {instance_id!r}"}
        try:
            return self._measure(thing, expected_instance_id=str(instance_id))
        except Refused as exc:
            return {"error": str(exc)}

    def _thing(self, instance_id):
        return next((t for t in self.scene.things() if str(t.id) == str(instance_id)), None)

    def grasp_reference(self, instance_id):
        """Freeze an original measured outline and its calibration for visual lift verification."""
        from ..sam3_grasp import bind

        obs = tools._obs(self.primitives)
        self.sync(obs)
        thing = self._thing(instance_id)
        if thing is None or thing.step != self.host.snap.step:
            measurement = self.remeasure(instance_id)
            thing = self._thing(instance_id)
        else:
            measurement = _result(thing)
        if not measurement.get("found") or thing is None or thing.step != self.host.snap.step:
            return measurement, None
        view_pose = self.view_pose(instance_id)
        if "error" not in view_pose:
            measurement["wrist_view"] = view_pose
        mask = next((thing.masks[name] for name in self.scene.order if name in thing.masks), None)
        if mask is None or mask.seq != self.host.snap.seq:
            return measurement, None
        view = self.scene.view(mask.cam)
        target = bind(self.primitives, obs, f"cam_{mask.cam}", mask.pixels, thing.label,
                      thing.center_xyz, thing.top, thing.step, view=self._lift_camera(view))
        return measurement, target

    def grasp_clearance(self, instance_id, error_mm, *, allow_tight=False):
        from ..grasp_clearance import GraspClearance

        return GraspClearance(self.host.rig, self.host.driver.chains, self.host._solids(),
                              instance_id, error_mm, check_palm=self.adaptive is not None,
                              allow_tight=allow_tight)

    @staticmethod
    def _lift_camera(view):
        camera = view.camera
        return sight.View(camera.matrix(), camera.pose, view.image.shape[:2])

    def lift_observation(self, obs, camera, query):
        """Give the short-lift verifier fresh upstream masks, camera geometry and robot outline."""
        if obs is self.primitives._last_obs:
            self.sync(obs)
            views = self.scene.views()
        else:
            # Existing lift checks can compare with a frozen frame from before the close.
            views = views_of(_snapshot(obs, {"step": 0}))
        view = views.get(check_cam(camera))
        if view is None:
            return None, [], None
        try:
            masks = self.scene.segment(view, text=query, min_score=.2)
        except Refused as exc:
            raise RuntimeError(str(exc)) from exc
        return self._lift_camera(view), [m.mask for m in masks if 20 <= m.area <= .45 * m.mask.size], view.robot

    def things(self):
        return {"things": [_result(t) for t in self.scene.things()]}

    def _measure(self, target, base=None, *, binding=None, expected_instance_id=None):
        adaptive = self.adaptive
        if adaptive is not None:
            if not adaptive.take_primary():
                return {**(base or {}), "found": False, "status": "BUDGET_EXHAUSTED",
                        "geometry_error": "HexaShell episode measurement budget exhausted"}
            snapshot = adaptive.step(), adaptive.scene_revision
        self.scene.view_pose = None
        self.scene.last_shape = None
        thing = self.scene.measure(target)
        result = _result(thing, base)
        if adaptive is not None:
            if (self.adaptive is not adaptive or snapshot != (adaptive.step(), adaptive.scene_revision)):
                adaptive.event("gaph_primary_discarded", instance_id=expected_instance_id,
                               capture_step=snapshot[0], capture_revision=snapshot[1])
                return {**(base or {}), "found": False, "status": "STATE_STALE",
                        "geometry_error": "stale_primary_dependencies"}
            result = adaptive.record_primary(thing, result, binding, expected_instance_id=expected_instance_id)
        if (thing.id and result.get("status") != "STATE_STALE"
                and (adaptive is None or result["instance_id"] == str(thing.id))):
            self.view_poses.pop(str(thing.id), None)
            if result["found"] and self.scene.view_pose is not None:
                self.view_poses[str(thing.id)] = (self.host.snap.step, self.scene.view_pose)
        return result

    def targeted_view(self, instance_id, shape, exclude=()):
        pose = self.view_pose(instance_id)
        if "error" not in pose and pose["arm"] not in exclude:
            return pose
        if shape is None:
            return None
        busy = set(exclude) | {arm for arm in self.host.rig.arms if self.host.driver.squeezing(arm)}
        if busy == set(self.host.rig.arms):
            return None
        suggestion = self.scene._look_pose(shape, busy)
        if suggestion is None or suggestion[0] in busy:
            return None
        arm, point, pitch, visible = suggestion
        wrist = self.scene.wrist_of(arm)
        if visible.get(wrist, 0.) < .50:
            return None
        return dict(arm=arm, xyz=[round(float(v), 3) for v in point], pitch=pitch, yaw=0., roll=0.)

    def shared_frames(self, thing):
        """Use the exact mask, RGB pixels and camera pose accepted by HexaShell."""
        frames = {}
        for name, mask in thing.masks.items():
            registered, view = self.scene.mask_and_view(mask)
            if registered.seq != thing.seq or view.seq != thing.seq:
                continue
            camera = f"cam_{name}"
            calibration = self._lift_camera(view)
            pixels = np.asarray(mask.pixels, dtype=bool)
            if pixels.shape != calibration.shape:
                continue
            frames[camera] = dict(view=calibration, rgb=view.image, mask=pixels, robot=view.blind,
                                  camera_id=camera, frame_id=thing.seq, capture_step=thing.step,
                                  calibration_version=thing.seq, mask_id=mask.id, score=mask.score,
                                  prompt=dict(mask.prompt), distortion="pinhole")
        return frames

    def view_pose(self, instance_id):
        pose = self.view_poses.get(str(instance_id))
        if pose is None or pose[0] != self.primitives.env.get_status()["step"]:
            return {"error": "No current HexaShell wrist pose for this instance; measure it first"}
        return pose[1]

    def back_project(self, primitives, obs, row, col, camera):
        self.sync(obs)
        return self._project(row, col, camera)

    def project(self, row, col, camera="cam_head", *, z=None, pair=None):
        self.sync(tools._obs(self.primitives))
        return self._project(row, col, camera, z=z, pair=pair)

    def _project(self, row, col, camera, *, z=None, pair=None):
        try:
            spot = self.host._to_world(camera, (col, row), z=z, pair=pair)
            if spot.xyz is None:
                return {"error": spot.warning or "HexaShell has no surface measurement"}
            cam = self.scene.view(check_cam(camera)).camera
            depth = cam.project([spot.xyz])[1][0]
            return dict(camera=camera, pixel=[row, col], world_xyz=spot.xyz, depth_m=float(depth),
                        surface="table" if "table top" in spot.source else "object",
                        geometry_source="hexashell", source=spot.source, warning=spot.warning,
                        gap_mm=spot.gap_mm)
        except (Refused, ValueError) as exc:
            return {"error": str(exc)}

    def close(self):
        self.scene.close()


def bind_planner(kit, harness):
    """Route optional instance and pixel queries through the normal PyRUA ledger."""
    if kit.evidence_adapter is None:
        raise ValueError("Use the PoS + OpenVL fusion profile with HexaShell perception")

    def remeasure(instance_id):
        return kit.robo._readonly("hexashell_remeasure", {"instance_id": instance_id})

    def things():
        return kit.robo._readonly("hexashell_things", {})["things"]

    def reobserve(instance_id):
        """Execute one current upstream wrist-view suggestion, then remeasure that instance."""
        robo = kit.robo
        pose = robo._readonly("hexashell_view_pose", {"instance_id": instance_id})
        move = robo._stateful("move_pose", {**pose, "allow_half_turn": False},
                              lambda result: robo._move(pose["arm"], pose["xyz"], result))
        return {"move": move, "measurement": remeasure(instance_id) if move.reached and not move.blocked else None}

    def to_world(row, col, camera="cam_head", *, z=None, pair=None):
        """Project a current pixel. Optional pair=(camera, (x, y)) uses HexaShell pixel order."""
        return kit.robo._readonly("hexashell_to_world", dict(row=row, col=col, camera=camera, z=z, pair=pair))

    kit._globals.update(hexashell_remeasure=remeasure, hexashell_reobserve=reobserve,
                        hexashell_things=things, hexashell_to_world=to_world)
    original_prompt = harness.prompt
    harness.prompt = lambda: original_prompt() + """

### HexaShell perception through PoS + OpenVL
OpenVL Grounding, `robo.locate`, `locate_candidate` and `robo.back_project`
use HexaShell SAM3 and calibrated RGB perception. After a Grounding result, use
`locate_candidate(binding_id, candidate_number)` on the chosen outline to obtain
its 3D pose without segmenting the source image again. After identifying the
intended target, use the latest measurement to plan the action. A single-view height is
uncertain. If the result suggests a wrist view and you need it, call
`hexashell_reobserve(result.instance_id)` to execute that pose through the normal
executor and remeasure the same object. `hexashell_remeasure(instance_id)` only
measures from the current images. `hexashell_things()` lists remembered observations; their
source steps can be old. `hexashell_to_world(row, col, camera, z=..., pair=...)`
accepts either an explicit plane height or a second pick `(camera, (x, y))`.
Use current frames. Task-specific legacy insert observation helpers are unavailable.
"""
    harness.provenance["perception_backend"] = "upstream_hexashell"
    kit.evidence_adapter.provenance["segmentation_backend"] = "upstream_hexashell_sam3"
    kit.evidence_adapter.persist()
