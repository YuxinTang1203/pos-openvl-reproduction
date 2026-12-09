"""Connect native RoboDojo observations and OpenVL to upstream HexaShell vision."""

from __future__ import annotations

import json

from hexashell.errors import Refused
from hexashell.robot.host import RobotHost
from hexashell.state import CAMERA_KEYS, STATUS_KEY, parse_obs
from hexashell.vision.cameras import cameras_for, check_cam
from hexashell.vision.sam3_client import Sam3Client, Sam3Error
from hexashell.vision.scene import Scene, views_of

from . import robodojo_sight as sight
from . import robodojo_tools as tools
from .sam3_local import Segmented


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
            text = base.get("text_prompt")
            source = self.scene.register(view, mask, text or "selected OpenVL mask", base["score"],
                                         {"text": text} if text else {})
            return self._measure(source, base)
        except Refused as exc:
            return {**base, "geometry_source": "hexashell", "geometry_error": str(exc)}

    def remeasure(self, instance_id):
        self.sync(tools._obs(self.primitives))
        thing = self._thing(instance_id)
        if thing is None:
            return {"error": f"Unknown HexaShell instance {instance_id!r}"}
        try:
            return self._measure(thing)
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

    def _measure(self, target, base=None):
        self.scene.view_pose = None
        thing = self.scene.measure(target)
        if thing.id:
            self.view_poses.pop(str(thing.id), None)
            if thing.found and self.scene.view_pose is not None:
                self.view_poses[str(thing.id)] = (self.host.snap.step, self.scene.view_pose)
        return _result(thing, base)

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
