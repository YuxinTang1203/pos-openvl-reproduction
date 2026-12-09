# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo under its own evaluation client as that client is configured: no depth image.

``pyrualean.robodojo_xpl`` is the RoboDojo robot under RoboDojo's own evaluation client with
the depth image and the camera matrices its simulator can give.  Those are switched off in
the client's configuration (``env_cfg/arx_x5.yml``: ``approximate_depth``, ``depth``,
``intrinsic_matrix``, ``extrinsic_matrix``; RoboDojo PR 2), a policy cannot switch them on
from its side, and no adapter on the leaderboard reads them.  The robot here is the same
robot with perception that needs no more than that default: ``locate`` measures an object
from its masks in the cameras that see it (:mod:`pyrualean.hosts.robodojo_sight`),
``back_project`` answers for the object under a pixel, ``camera_meta`` is worked out from the
robot's state.  Motion and the gripper are unchanged.

The host is :mod:`pyrualean.hosts.xpolicylab_robodojo_rgb`.  There is no VLA in that host:
run the robot with ``--primitives no-vla``.
"""

from __future__ import annotations

import math
import copy
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from .robodojo import (
    ArmState,
    Gripper,
    Home,
    Move,
    ObjectPose,
    Pick,
    RobodojoRobot,
    Segment,
    State,
    WorldPoint,
    _camera,
    _tuple3,
)
from .robots import RobotAdapter


@dataclass(frozen=True)
class ObjectSight(ObjectPose):
    """Outcome of ``locate``: an object measured from its masks in the colour cameras.

    With ``v36_mast3r_auto``, ``multiview_geometry`` is the automatic SAM3 /
    MASt3R / calibrated-triangulation result. Its visible-surface median,
    principal direction and supported extent are hypotheses, not a complete
    object pose. Legacy centre/height/grasp fields stay None in this mode;
    inspect status and source_step, and do not substitute a guessed height.
    The centre/height definitions below apply to the legacy geometry backend.

    found: SAM3 produced a mask scoring at least ``min_score``.
    center_xyz: [x, y, z] of the middle of the smallest rectangle around the
        object's footprint, at half its height above the table, metres.  A
        handle, a spout or a tail is part of the footprint and moves the
        middle away from the body's.  None when no 3D measurement was
        possible (see ``note``).
    top_z: height of the object's top surface.
    height_m: ``top_z`` above the table surface (0.765 m).
    length_m / width_m: the long and the short side of the smallest rectangle
        around the footprint.
    long_axis_deg: direction of the long side on the table, degrees from +x
        (-90 .. 90); of a square, one of its sides.
    grasp_yaw: the ``yaw`` for ``move_to(..., pitch=90, yaw=grasp_yaw)``:
        pointing straight down, the fingers then close across the short side
        (a cube's: across two faces).
    views: how many cameras agreed on the measurement.  1: nothing but the
        camera asked saw the object, and its height is a guess (see
        ``locate``); ``note`` says which guess.
    score: SAM3 confidence.
    centroid: (row, col) of the mask in the image, as ``Segment.centroid``.
    area_px: mask pixels.
    camera: the camera measured from.
    note: what limits the measurement (one camera only; two that agree only
        roughly; the mask is the robot's own arm, or not on the table; too
        flat or too far to measure), else None.
    cube_top: DINOv2 top-face refinement of the selected SAM3 mask when
        enabled and the measured object is cube-sized. Use xyz_m on status ok.

    The object is taken to stand on the table.  What other things or the
    robot's own arm hide of it is not measured, so a partly hidden object
    comes out smaller and off-centre.  A held object is usually not found from
    the head camera.
    """

    views: int = 1
    multiview_geometry: dict[str, Any] | None = None
    instance_id: str | None = field(default=None, repr=False)
    cube_top: dict[str, Any] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class SeenPoint(WorldPoint):
    """Outcome of ``back_project``: the point seen at one pixel.

    xyz: world [x, y, z], metres: where the pixel's ray meets the object under
        the pixel, or the table.
    depth_m: distance of that point along the camera's optical axis.
    surface: ``"object"`` when the pixel lies on something that could be
        measured, ``"table"`` when the point is on the table top (z = 0.765):
        the pixel shows the table, or something too flat or too far to measure.
    """

    surface: str = "table"
    views: int | None = None
    height_guess: bool = False
    multiview_geometry: dict[str, Any] | None = None


def object_sight_from_payload(p: dict[str, Any], camera: str) -> ObjectSight:
    """Parse original RGB geometry identically for text and selected masks."""
    centroid = p.get("centroid_rc") or ()

    def num(key: str) -> float | None:
        return float(p[key]) if p.get(key) is not None else None

    center = p.get("center_xyz")
    note = p.get("geometry_error") or p.get("height_guess")
    return ObjectSight(
        found=bool(p.get("found")),
        center_xyz=_tuple3(center) if center is not None else None,
        top_z=num("top_z"), height_m=num("height_m"), length_m=num("length_m"),
        width_m=num("width_m"), long_axis_deg=num("long_axis_deg"), grasp_yaw=num("grasp_yaw"),
        score=num("score"),
        centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
        area_px=int(p.get("area_px") or 0), camera=str(p.get("camera", camera)),
        note=str(note) if note else None, views=int(p.get("views") or 1),
        multiview_geometry=copy.deepcopy(p.get("multiview_geometry")),
        instance_id=p.get('instance_id'),
    )


class RobodojoOfficialColourRobot(RobodojoRobot):
    """The RoboDojo dual-arm station: two 6-DoF ARX-X5 arms with parallel grippers at a table.

    World frame: x runs across the table (the LEFT arm is at negative x and
    appears on the LEFT of the head image), y points away from the robot
    towards the far edge of the table, z is up; metres.  Orientations are unit
    quaternions ordered [w, x, y, z].  The arms are ``"left"`` and ``"right"``
    (``robo.LEFT`` / ``robo.RIGHT``); a motion call names one arm and holds
    the other where it is.

    ``move_to`` drives an arm's GRASP POINT, the middle of the finger pads
    (``state().left.tcp_pos``), to a world position, with an orientation given
    in degrees: ``pitch`` is how far the gripper points below the horizontal
    (0 level, 90 straight down), ``yaw`` the heading of the pointing direction
    on the table (0 away from the robot, +90 towards the robot's left, -90
    towards its right) and ``roll`` the turn of the fingers about the pointing
    direction (0: side by side, as at the start).  Pointing straight down, the
    fingers close along the line at ``yaw`` degrees from +x (counter-clockwise
    seen from above): ``locate``'s ``grasp_yaw`` is that line across an
    object's narrow side.  The table
    surface is at z = 0.765; the arms stand on it at x = -0.30 and +0.30,
    y = -0.45.

    Two gripper conventions, do not mix them up.  COMMANDS are signed:
    ``robo.CLOSE`` (1) closes, ``robo.OPEN`` (-1) opens, ``robo.KEEP`` (0)
    leaves the gripper as it is.  MEASUREMENTS (``state().left.gripper``,
    ``Gripper.opening``) are openings: 1.0 = open, 0.0 = closed on nothing.

    Every native action (one step of ``move_to``, ``set_gripper`` or
    ``home``, one VLA action) counts against the episode's
    native-action budget; when it is spent the state reports ``truncated``
    and motion calls raise ``EpisodeFinished``.  Motion calls block until the
    primitive finishes and return a typed result; nothing is queued.

    Perception is from colour images alone; there is no depth image.  A fixed
    head camera (``cam_head``, the whole table) and one wrist camera per arm
    (``cam_left_wrist``, ``cam_right_wrist``), 640x480 each, and where each
    one is, is known from the robot's state.  ``locate`` finds an object by a
    text prompt and measures it in 3D (centre, top, footprint, heading) from
    the cameras that see it: it takes two of them to measure a height.
    ``segment`` / ``back_project`` give a mask centroid and the world point at
    one pixel.  Object poses are never given.

    The frozen Pi0.5 VLA (``pi0_pick``) is a learned dual-arm policy trained on
    demonstrations of this benchmark's tasks.
    """

    NAME: ClassVar[str] = "robodojo_xpl_rgb"
    RESULT_TYPES: ClassVar[tuple[type, ...]] = (
        State,
        ArmState,
        Move,
        Gripper,
        Home,
        ObjectSight,
        Pick,
        Segment,
        SeenPoint,
    )
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (*RobodojoRobot.SUMMARY_KEYS, "views", "surface", "multiview_geometry")

    def __init__(self, backend, **options):
        super().__init__(backend, **options)
        toolkit = getattr(backend, "toolkit", None)
        if getattr(toolkit, "hexashell_perception", None) is not None:
            self.ABSENT_MEMBERS = self.ABSENT_MEMBERS | {
                "observe_insert_features", "measure_insert_features", "align_held_insert",
                "find_resting_insert_tubes", "measure_held_insert_tip",
            }

    def _reported_success(self) -> bool:
        # RoboDojo's client ends the episode itself the moment the task is solved, and reports
        # that verdict; by then no action is taken any more, so the hosts may stop there too
        return bool(self._backend.solved())

    def camera_meta(self, camera: str = "cam_head", *, step: int = -1) -> dict[str, Any]:
        """Return the calibration of one camera at a recorded step as a dict.

        Keys: ``shape`` (image shape), ``intrinsic_matrix`` (3x3) and
        ``extrinsic_matrix`` (4x4 camera-to-world; the camera looks down its
        own -z axis with +y up).  The head camera is fixed; a wrist camera
        moves with its arm, and its pose is worked out from that arm's state.
        """
        toolkit = getattr(self._backend, "toolkit", None)
        if getattr(toolkit, "hexashell_perception", None) is not None:
            return super().camera_meta(camera, step=step)

        from .hosts import robodojo_sight as sight

        camera = _camera(camera, self.CAMERAS)
        if camera == "cam_head":
            view = sight.head_view()
        else:
            arm = self.state(step).arm("left" if camera == "cam_left_wrist" else "right")
            view = sight.wrist_view([*arm.eef_pos, *arm.eef_quat])
        k = [[view.fx, 0.0, view.cx], [0.0, view.fy, view.cy], [0.0, 0.0, 1.0]]
        return {
            "shape": [view.shape[0], view.shape[1], 3],
            "intrinsic_matrix": k,
            "extrinsic_matrix": [[float(v) for v in row] for row in view.pose],
        }

    def observe_insert_features(self, camera: str, *, tube_hint=None, slot_hint=None,
                                holder: str | None = None, alignment: bool = False) -> dict[str, Any]:
        """Find a tube tip or open blue rack slot near rough world XYZ hints.

        Each hint is in metres. Returns an episode-local observation_id,
        the detected pixels_rc in the original image and reasons for any
        unavailable features. Use the same hints in later views. For a held
        tube, specify the holding arm and its estimated narrow-end position.
        Move only the other arm for an extra wrist view. Keep the rack and
        tube stationary and avoid contact with the scene.

        With alignment=True, capture the orange cap silhouette and visible
        rack rims. This supports estimating the axis and recovering the target
        opening from adjacent rims when the gripper occludes the centre.
        """
        return self._readonly("observe_insert_features", {
            "camera": _camera(camera, self.CAMERAS),
            "tube_hint": tube_hint, "slot_hint": slot_hint, "holder": holder, "alignment": alignment,
        })

    def measure_insert_features(self, observation_ids) -> dict[str, Any]:
        """Triangulate tip and slot points from two or three RGB observations.

        Include an observation from the current step. Across steps, the rack
        must stay static and the tube must remain rigidly held by the same
        stationary holder. Only use xyz_m for points with status "ok". The
        measurement checks public holder state, viewing geometry and a 2 px
        per-view reprojection limit. Grasp slip can invalidate a measurement.
        """
        return self._readonly("measure_insert_features", {"observation_ids": list(observation_ids)})

    def align_held_insert(self, slot_hint, *, holder: str, viewing_poses,
                          max_corrections: int = 4, regrasp: bool = False,
                          wrist_refine: bool | Literal["components"] = False) -> dict[str, Any]:
        """Reobserve a held tube above its target slot, correct tilt and centre, and verify.

        Pass a coarse slot XYZ in metres and clear idle-wrist poses in
        (TCP XYZ, pitch, yaw, roll) format. Keep the tube above the rack
        before calling. Moves both arms sequentially and keeps the holder
        closed. On success returns the verified grasp rotation and offset
        needed for vertical descent. Ends above the rack on success. With
        regrasp=True on the right arm, a measured large tilt with a failed
        correction can trigger one tabletop set-down, RGB reacquisition,
        a cap-side grasp, and a new above-rack alignment. The right arm
        verifies the lifted grasp before carrying the tube back to the rack.
        Set wrist_refine=True to remeasure and correct the regrasp from close
        range before closing and verify suspected cap slip in a second camera
        during the approach. The experimental "components" setting uses
        separate lateral, axial, and yaw gates and the earlier descent check.
        Use it with the clear front-right tabletop of the insert_tubes task.
        """
        from .robodojo_insert_control import align_above_slot

        poses = tuple(viewing_poses)
        if regrasp and holder != "right":
            raise ValueError("Tabletop regrasp is available for the right arm")
        first = align_above_slot(self, slot_hint, holder=holder, viewing_poses=poses,
                                 max_corrections=max_corrections)
        if not regrasp or first["descent"] is not None:
            return first
        from .robodojo_insert_regrasp import recover_insert_grasp

        recovery = recover_insert_grasp(self, first, slot_hint, poses,
                                        max_corrections=max_corrections, wrist_refine=wrist_refine,
                                        verify_cap_slip=wrist_refine is True)
        retry = recovery["alignment"]
        outcome = retry or first
        status = outcome["status"] if recovery["status"] == "not_applicable" else recovery["status"]
        return {**outcome, "status": status, "initial_alignment": first, "regrasp": recovery}

    def find_resting_insert_tubes(self, camera: str = "cam_head") -> list[dict[str, Any]]:
        """Find flat orange-capped tubes and their cap headings in calibrated RGB."""
        return self._readonly("find_resting_insert_tubes", {"camera": _camera(camera, self.CAMERAS)})["tubes"]

    def measure_held_insert_tip(self, tube_hint, *, holder: str, viewing_poses,
                                mode: str = "active", max_std_m: float = .003) -> dict[str, Any]:
        """Measure a held tube tip in calibrated RGB, moving only the idle arm if needed.

        Pass a rough world XYZ for the narrow tube end and a sequence of idle-arm
        (TCP XYZ, pitch, yaw, roll) poses in metres/degrees. Supply a clear first
        pose for approaching and retreating, and keep the holder and scene clear
        along the paths. Active mode only moves if the available measurements are
        insufficient. Fixed mode uses the rig as-is; preset visits poses in order.
        Returns measurement evidence and the native action steps spent on views.
        max_std_m bounds the estimated pixel-noise contribution to XYZ uncertainty.
        """
        from .robodojo_insert_views import measure_held_tip

        return measure_held_tip(self, tube_hint, holder, viewing_poses, mode=mode, max_std_m=max_std_m)

    def back_project(self, row: int, col: int, camera: str = "cam_head") -> SeenPoint:
        """Return the world point seen at one pixel of the current image of ``camera``.

        In ``v36_mast3r_auto``, this automatically invokes MASt3R through
        the selected SAM3 instance and other current public RGB cameras.
        Only a supported triangulated surface point within 3 original pixels
        is returned. Missing support raises a tool error with measurement
        diagnostics; there is no table-plane or guessed-depth fallback.
        ``multiview_geometry`` retains status/source/uncertainty. This does
        not verify a semantic tip/hole. The following describes legacy mode.

        There is no depth image, so a pixel alone is only a ray.  The object
        under the pixel is segmented from that pixel (SAM3) and measured as
        ``locate`` measures one, and the answer is where the pixel's ray
        meets it.  A pixel on the table top itself gives the point of the
        table it shows, exactly.

        Args:
            row / col: pixel, row 0 at the top, col 0 at the left (images are
                480 rows x 640 cols).
            camera: the camera the pixel was read from (default ``"cam_head"``).
        Returns:
            SeenPoint; check ``surface``.  ``"object"``: ``xyz`` is on the
            object under the pixel, as well as ``locate`` would measure that
            object from this camera and the others that see it.
            ``"table"``: ``xyz`` is on the table top; a pixel that shows
            something too flat or too far to measure also answers so.  A thin
            part in mid-air (a peg, a handle, a cable) is not measured
            reliably: reason from the image and from ``locate`` of the whole
            object instead.
        Raises:
            ToolError: pixel out of range, or it looks past the table.
        """
        camera = _camera(camera, self.CAMERAS)
        kwargs: dict[str, Any] = {"row": int(row), "col": int(col), "camera": camera}
        p = self._readonly("back_project", kwargs)
        pixel = p.get("pixel") or (int(row), int(col))
        return SeenPoint(
            pixel=(int(pixel[0]), int(pixel[1])),
            xyz=_tuple3(p.get("world_xyz")),
            depth_m=float(p.get("depth_m", math.nan)),
            camera=str(p.get("camera", camera)),
            surface=str(p.get("surface") or "table"),
            views=p.get("views"), height_guess=bool(p.get("height_guess")),
            multiview_geometry=copy.deepcopy(p.get("multiview_geometry")),
        )

    def locate(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> ObjectSight:
        """Find an object by a text prompt and measure it in 3D from the colour cameras.

        In ``v36_mast3r_auto``, SAM3 source segmentation automatically runs
        MASt3R matching and calibrated triangulation inside this call. Read
        ``multiview_geometry`` for status, native clock, visible-surface
        median/direction/extent, conditional uncertainty and inference count.
        ``center_xyz``, ``top_z``, ``height_m`` and ``grasp_yaw`` stay None:
        visible surface support does not measure whole-object shape or a tip.
        No separate model helper is required. Unknown support stays unknown.
        The following centre/height workflow applies only to legacy mode.

        SAM3 segments the current image of ``camera`` (as ``segment``); the
        same object is then looked for in the other two cameras, and its
        height and footprint are those that fit every camera that shows it.
        One camera cannot measure a height: a low deep thing and a tall
        shallow one look alike from it.  ``views`` says how many cameras
        agreed.  Nothing moves.

        Args:
            text_prompt: one object by its visible properties, e.g. ``"the
                small red cube on the left"``.
            camera: ``"cam_head"`` (default; the whole table),
                ``"cam_left_wrist"`` or ``"cam_right_wrist"`` (close up, from
                the gripper).
            min_score: masks scoring below this are reported as not found.
        Returns:
            ObjectSight.  For a top grasp: ``move_to([x, y, top_z + 0.09],
            pitch=90)`` above it, ``locate`` it again from there (the wrist
            camera then looks down on it and the reading is good to 1-2 mm),
            turn to ``yaw=grasp_yaw`` and go down to the height to hold it
            at.  With ``views >= 2`` and no ``note`` a block, a can, a bowl
            or the body of a bottle is measured to 1-3 mm; a ``note`` that
            the cameras agree only roughly leaves the height uncertain.  With
            ``views == 1`` the height is a guess, the tallest upright shape
            that fits the one image: close for a box or a can, wrong for a
            bowl, a cup or anything wider above than below, and for a tall
            thing that tapers; ``center_xyz`` is then off, along the line
            away from the robot, by about half of what the height is wrong
            by.  An object once measured with ``views >= 2`` keeps that height
            in later calls with the same prompt.  No position comes back
            (``center_xyz`` None, ``note`` says why) for a mask on the robot's
            own arm or on something that is not on the table.  The mask is
            the best match for the text, not proof of identity: check it
            against the image.
        Raises:
            ToolError: the camera image or the SAM3 service is unavailable.
        """
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._readonly("locate", kwargs)
        return object_sight_from_payload(p, camera)


ADAPTER = RobotAdapter(
    name="robodojo_xpl_rgb",
    robot_cls=RobodojoOfficialColourRobot,
    host="pyrualean.hosts.xpolicylab_robodojo_rgb",
    knowledge="robodojo_xpl_rgb",
    blurb="a dual-arm ARX-X5 robot in the RoboDojo benchmark",
    guides_subdir="",
    guide_names=(),
    show_examples=(
        "`robo.show('cam_head')`, `robo.show('cam_left_wrist')` or `robo.show('cam_right_wrist')`"
    ),
    services="a frozen Pi0.5 VLA and a SAM3 segmentation service",
    services_novla="a SAM3 segmentation service",
)


__all__ = ["ADAPTER", "ObjectSight", "RobodojoOfficialColourRobot", "SeenPoint"]
