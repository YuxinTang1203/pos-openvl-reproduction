"""Episode-local native RGB observations of a tube tip and open rack slot."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

import numpy as np

from ..openvl_geometry import project_to_plane
from ..robodojo_insert_alignment import cap_support, fit_held_tube, fit_rack_slot
from ..robodojo_insert_geometry import measure_feature, rack_openings, slot_centre, tube_tip
from ..robodojo_insert_regrasp import resting_tubes
from . import robodojo_kinematics as kin
from . import robodojo_tools as tools


class InsertObservations:
    def __init__(self, primitives, steps):
        self.primitives = primitives
        self.steps = steps
        self.observations = {}
        self.serial = 0

    def resting(self, camera="cam_head"):
        obs = tools._obs(self.primitives)
        image = tools._camera(obs, camera)
        view = tools._view(camera, tools._shown(obs))
        if view is None or image is None or image.get("color") is None:
            raise ValueError("Camera has no calibrated RGB")
        rgb = np.asarray(image["color"])[..., :3].astype("uint8")
        candidates = self.primitives.sam3_client.segment_all(
            rgb, text_prompt="white tube with orange cap", min_score=0.26,
        )
        return {"tubes": resting_tubes(rgb, view, sorted(candidates, key=lambda mask: mask.score or 0.,
                                                         reverse=True))}

    def observe(self, camera, *, tube_hint=None, slot_hint=None, holder=None, alignment=False):
        if holder is not None and holder not in tools.ARMS:
            raise ValueError("holder must be left or right")
        hints = {}
        for name, value in (("tube_tip", tube_hint), ("slot", slot_hint)):
            if value is not None:
                hint = np.array(value, dtype=float, copy=True)
                if hint.shape != (3,) or not np.isfinite(hint).all():
                    raise ValueError("Each hint must be a finite world XYZ triple")
                hints[name] = hint
        if not hints or (holder is not None and "tube_tip" not in hints):
            raise ValueError("Provide a feature hint and use holder only with a tube hint")
        if alignment and tube_hint is not None and holder is None:
            raise ValueError("Tube alignment requires a holding arm")

        obs = tools._obs(self.primitives)
        cam = tools._camera(obs, camera)
        state = tools._shown(obs)
        view = tools._view(camera, state)
        if view is None or cam is None or cam.get("color") is None:
            raise ValueError("Camera has no calibrated RGB observation")
        rgb = np.asarray(cam["color"])[..., :3].astype("uint8")
        if rgb.shape[:2] != view.shape:
            raise ValueError("RGB and calibration dimensions differ")

        holding = self.holder_state(state, holder)
        pixels, unavailable, projections, evidence = {}, {}, {}, {}
        for name, hint in hints.items():
            try:
                if name == "tube_tip":
                    grasp = None
                    if holding is not None:
                        pose, _ = holding
                        grasp = pose[:3] + kin.rot_from_quat(pose[3:])[:, 0] * kin.TCP_OFFSET
                    if alignment:
                        prompts = (("orange cap", True), ("yellow cap", True),
                                   ("white tube with orange cap", False))
                        for prompt, cap_masks in prompts:
                            candidates = self.primitives.sam3_client.segment_all(
                                rgb, text_prompt=prompt, min_score=0.2,
                            )
                            try:
                                evidence[name] = cap_support(
                                    rgb, view, grasp, candidates, cap_masks=cap_masks,
                                )
                            except ValueError as exc:
                                unavailable[name] = str(exc)
                            else:
                                unavailable.pop(name, None)
                                break
                        continue
                    candidates = self.primitives.sam3_client.segment_all(
                        rgb, text_prompt="white test tube" if holding else "white tube with orange cap",
                        min_score=0.3 if holding else 0.2,
                    )
                    rc = tube_tip(rgb, view, hint, candidates, grasp_xyz=grasp)
                else:
                    if alignment:
                        rims = rack_openings(rgb, view, hint, search_radius_m=.18)
                        if not rims:
                            raise ValueError("No closed rack rims found")
                        evidence[name] = [rc.tolist() for _, rc in rims]
                        continue
                    rc = slot_centre(rgb, view, hint)
                    projections[name] = project_to_plane(view, *rc, hint[2])["xyz_m"]
                pixels[name] = rc.tolist()
            except ValueError as exc:
                unavailable[name] = str(exc)

        self.serial += 1
        index = self.steps.index(-1)
        self.observations[self.serial] = {
            "view": view, "pixels": pixels, "hints": hints, "holder": holder,
            "holder_state": holding, "step": index, "camera": camera,
            "alignment": alignment, "evidence": evidence,
        }
        if len(self.observations) > 32:
            del self.observations[next(iter(self.observations))]
        return {"observation_id": self.serial, "step": index, "camera": camera,
                "pixels_rc": deepcopy(pixels), "unavailable": unavailable,
                "conditional_plane_xyz_m": projections,
                "alignment_visible": list(evidence)}

    @staticmethod
    def holder_state(state, holder):
        if holder is None:
            return None
        pose = np.array(state.get(f"{holder}_ee_pose"), dtype=float, copy=True)
        if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-6:
            raise ValueError("Holder pose unavailable")
        return pose, tools._opening(state, holder)

    def measure(self, observation_ids):
        ids = list(observation_ids)
        if not 2 <= len(ids) <= 3 or len(set(ids)) != len(ids):
            raise ValueError("Provide two or three distinct insert observation IDs")
        if any(type(identifier) is not int or identifier not in self.observations for identifier in ids):
            raise ValueError("Unrecognized or expired insert observation ID")
        records = [self.observations[identifier] for identifier in ids]
        current = self.steps.index(-1)
        if max(record["step"] for record in records) != current:
            raise ValueError("At least one observation must follow the most recent motion")
        if any(record.get("alignment") for record in records):
            if not all(record.get("alignment") for record in records):
                raise ValueError("Use either alignment observations or point observations")
            return self.measure_alignment(records, current)
        by_feature = defaultdict(list)
        for record in records:
            for name in record["hints"]:
                by_feature[name].append(record)
        points = {}
        for name, requested in by_feature.items():
            hint = requested[0]["hints"][name]
            if any(not np.array_equal(item["hints"][name], hint) for item in requested):
                raise ValueError("Use the same target hint across observations")
            sources = [item for item in requested if name in item["pixels"]]
            if len(sources) < 2:
                points[name] = {"status": "unknown", "reason": "feature_needs_two_views", "xyz_m": None}
                continue
            if name == "tube_tip":
                self.check_holder(sources, current)
            fit = measure_feature([item["view"] for item in sources],
                                  [item["pixels"][name] for item in sources],
                                  hint, max_offset_m=0.065 if name == "tube_tip" else 0.045)
            points[name] = {**fit, "pixels_rc": [item["pixels"][name] for item in sources],
                            "cameras": [item["camera"] for item in sources]}
        accepted = {name for name, point in points.items() if point["status"] == "ok"}
        if accepted == {"tube_tip", "slot"}:
            correction = np.asarray(points["slot"]["xyz_m"]) - points["tube_tip"]["xyz_m"]
            return {"status": "ok", "points": points, "slot_minus_tip_xyz_m": correction.tolist()}
        status = "ok" if accepted == points.keys() else "partial" if accepted else "unknown"
        return {"status": status, "points": points, "slot_minus_tip_xyz_m": None}

    def measure_alignment(self, records, current):
        points = {}
        for name in ("tube_tip", "slot"):
            requested = [record for record in records if name in record["hints"]]
            if not requested:
                continue
            hint = requested[0]["hints"][name]
            if any(not np.array_equal(record["hints"][name], hint) for record in requested):
                raise ValueError("Use the same target hint across observations")
            sources = [record for record in requested if name in record["evidence"]]
            if len(sources) < 2:
                points[name] = {"status": "unknown", "reason": "feature_needs_two_views", "xyz_m": None}
                continue
            views = [record["view"] for record in sources]
            evidence = [record["evidence"][name] for record in sources]
            if name == "slot":
                points[name] = fit_rack_slot(views, evidence, hint)
            else:
                self.check_holder(sources, current)
                pose, _ = sources[-1]["holder_state"]
                grasp = pose[:3] + kin.rot_from_quat(pose[3:])[:, 0] * kin.TCP_OFFSET
                fit = fit_held_tube(views, evidence, grasp)
                points[name] = {**fit, "xyz_m": fit["tip_xyz_m"]}
        return {"points": points}

    def check_holder(self, sources, current):
        first = min(sources, key=lambda item: item["step"])
        holder = first["holder"]
        if any(item["holder"] != holder for item in sources):
            raise ValueError("Tube observations must use the same holder")
        if first["step"] == current:
            return
        if holder is None:
            raise ValueError("Cross-step tube measurement requires a stationary holding arm")
        reference, opening = first["holder_state"]
        recorded = self.steps.records[first["step"] + 1:current + 1]
        observations = [item["holder_state"] for item in sources]
        observations.append(self.holder_state(tools._shown(tools._obs(self.primitives)), holder))
        states = [*observations, *(self.holder_state(item["state"], holder) for item in recorded)]
        for pose, grip in states:
            rotation_cosine = abs(np.dot(reference[3:], pose[3:]) /
                                  (np.linalg.norm(reference[3:]) * np.linalg.norm(pose[3:])))
            if (np.linalg.norm(pose[:3] - reference[:3]) > 0.002
                    or rotation_cosine < np.cos(np.deg2rad(0.5))
                    or abs(grip - opening) > 0.02):
                raise ValueError("Holding arm or gripper moved between observations")
