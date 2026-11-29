"""Hang-mug recovery branches between Fusion Python cells."""

from functools import wraps
import re
import time

import numpy as np

from . import mug_staging, sam3_grasp
from .arms import _to_png
from .hosts import robodojo_kinematics as kin, robodojo_tools as tools

PROMPT = """
# Hang-mug execution
The controller automatically delivers a wrist observation after the first reliable
head localization of each mug. After a close approach fails it can verify and stage
the same mug from a body grasp. Read mug_execution in the cell response before
choosing the next action. A staged mug needs fresh grounding and a new grasp plan.
Only the task outcome, after releasing and withdrawing, counts as a hung mug.
Read camera_meta once per camera and observation outside pixel loops.
""".strip()

MUG = re.compile(r"\b(?:mugs?|cups?)\b", re.I)
RACK = re.compile(r"\b(?:rack|stand|hooks?|pegs?|holder|tree)\b", re.I)
# Front tabletop: use only reachable pads with a fresh clear footprint.
PAD_OFFSETS = ((0., -.16), (.15, -.11), (-.15, -.11), (0., .16))


class MugRecoveryBoundary(RuntimeError):
    """Stop the remainder of a cell before closing after a blocked approach."""


def point(value):
    xyz = np.asarray(value, dtype=float)
    return xyz if xyz.shape == (3,) and np.isfinite(xyz).all() else None


class MugExecution:
    def __init__(self, helper, *, restage, match_motion_target=False):
        self.helper = helper
        self.robo = helper.robo
        self.adapter = helper.adapter
        self.kit = self.adapter.kit
        self.restage = restage
        self.focus = None
        self.targets = []
        self.match_motion_target = match_motion_target
        self.rack = None
        self.holder = None
        self.looked = []
        self.recovered = []
        self.shortfalls = []
        self.latest = None
        self.paused_at = None

        original = self.robo.locate_candidate

        @wraps(original)
        def locate_candidate(binding_id, candidate_number):
            result = original(binding_id, candidate_number)
            query = self.adapter.groundings[binding_id]["query"]
            self.remember(query, result.camera, result.center_xyz, result.top_z, result.grasp_yaw,
                          result.width_m, self.robo._ledger.records[-1].index)
            return result

        self.robo.locate_candidate = self.kit._globals["locate_candidate"] = locate_candidate
        if restage:
            self.install_contact_boundary()

    def install_contact_boundary(self):
        from inspect import signature

        original = self.robo.move_to
        contract = signature(original)

        @wraps(original)
        def checked_move(*args, **kwargs):
            bound = contract.bind(*args, **kwargs)
            bound.apply_defaults()
            command = bound.arguments
            result = original(*args, **kwargs)
            if self.focus is None or not result.blocked or result.truncated or command["gripper"] > 0:
                return result
            xyz = point(command["xyz"])
            target = self.contact_target(xyz)
            if target is None:
                return result
            center, top, *_ = target
            if (near_contact(xyz, center, top) and not self.known(self.recovered, center)
                    and all(self.robo.state().arm(a).gripper >= .90 for a in kin.ARMS)):
                self.focus = target
                self.paused_at = self.robo._ledger.records[-1].index
                raise MugRecoveryBoundary("Close approach blocked; inspect automatic recovery before closing.")
            return result

        self.robo.move_to = checked_move

    def remember(self, query, camera, center, top_z, yaw, width, index):
        center = point(center)
        if camera != "cam_head" or center is None or top_z is None or not isinstance(query, str):
            return
        if RACK.search(query):
            self.rack = np.r_[center[:2], top_z]
        elif MUG.search(query) and .025 <= top_z - kin.TABLE_Z <= .18:
            target = (center, float(top_z), float(yaw or 0.), width, index)
            if getattr(self, "match_motion_target", False):
                same = [item for item in self.targets if np.linalg.norm(item[0] - center) < .045]
                if not same or index >= max(x[-1] for x in same):
                    self.targets = [item for item in self.targets if np.linalg.norm(item[0] - center) >= .045]
                    self.targets = sorted([*self.targets, target], key=lambda item: item[-1])[-8:]
            if self.focus is None or index >= self.focus[-1]:
                self.focus = target

    def contact_target(self, xyz):
        if not getattr(self, "match_motion_target", False):
            return self.focus
        targets = [(float(np.linalg.norm(xyz[:2] - item[0][:2])), item) for item in self.targets
                   if near_contact(xyz, item[0], item[1])]
        targets.sort(key=lambda pair: pair[0])
        if not targets or (len(targets) > 1 and targets[1][0] - targets[0][0] < .018):
            return None
        return targets[0][1]

    def known(self, history, xyz, phase="grasp"):
        return any(p == phase and np.linalg.norm(center[:2] - xyz[:2]) < .075
                   for p, center in history)

    def inspect(self, center, top_z, arm, phase, second=None):
        self.looked.append((phase, center.copy()))
        if phase == "grasp":
            points = [np.r_[center[:2], top_z - .015], center + [0., 0., -.01]]
            if abs(points[0][2] - points[1][2]) < .01:
                points[1] -= [0., 0., .02]
        else:
            points = [center, second]
        report = self.helper.inspect_mug([xyz.tolist() for xyz in points], arm=arm, phase=phase)
        if report["status"] in ("no_clear_view", "observer_unavailable") and phase == "grasp":
            # Before closure the planned grasping wrist can look if the far wrist cannot reach.
            report = self.helper.inspect_mug([xyz.tolist() for xyz in points],
                                             arm=mug_staging.other_arm(arm), phase=phase)
        return report

    def recover(self, arm, center, top, yaw, width):
        if width is not None and width > .105:
            return {"status": "body_too_wide"}
        obs = tools._obs(self.helper.primitives)
        view, masks, robot = sam3_grasp.observe(self.helper.primitives, obs, "cam_head", "mug")
        if view is None or robot is None:
            return {"status": "target_unconfirmed"}
        # Use the stored instance location only to select a fresh head mask.
        row, col, depth = view.project(np.r_[center[:2], top - .015])
        if depth <= 0 or not (0 <= row < view.shape[0] and 0 <= col < view.shape[1]):
            return {"status": "target_unconfirmed"}
        candidates = []
        for mask in sam3_grasp.clean_masks(masks, robot):
            pixels = np.argwhere(mask)
            if len(pixels) >= 20:
                distance = np.linalg.norm(np.median(pixels, axis=0) - (row, col))
                candidates.append((distance, mask))
        candidates.sort(key=lambda candidate: candidate[0])
        if (not candidates or candidates[0][0] > 23
                or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 12)):
            return {"status": "target_unconfirmed"}
        native_step = self.helper.primitives.env.get_status()["step"]
        target = sam3_grasp.bind(self.helper.primitives, obs, "cam_head", candidates[0][1], "mug",
                                center, top, native_step)
        contact = np.r_[center[:2], np.clip(center[2], kin.TABLE_Z + .025, top - .008)]
        fields = {"arm": arm, "trigger": "automatic_recovery", "source_step": self.robo.state().step}
        for offset in PAD_OFFSETS:
            pad = center[:2] + offset
            if not (.10 <= abs(pad[0]) <= .42 and -.38 <= pad[1] <= -.07):
                continue
            if not self.helper.clear_pad(obs, contact, pad):
                continue
            # Point probes reject nearby non-mug obstacles in the landing footprint.
            footprint = np.array([pad, pad + [-.045, 0.], pad + [.045, 0.],
                                  pad + [0., -.045], pad + [0., .045]])
            rows, cols, depths = view.project(np.column_stack((footprint, np.full(5, kin.TABLE_Z))))
            h, w = view.shape
            if not all(d > 0 and 0 <= round(r) < h and 0 <= round(c) < w
                       and not robot[round(r), round(c)] for r, c, d in zip(rows, cols, depths)):
                continue
            if any(tools.probe(self.helper.primitives, round(r), round(c), "cam_head").get("surface")
                   != "table" for r, c in zip(rows, cols)):
                continue
            plan = self.helper.stage_target(target, fields, contact, yaw, pad, 65.)
            if plan["status"] != "no_clear_staging_path":
                return plan
        return {"status": "no_clear_reachable_pad"}

    def direct_reachable(self, xyz, yaw, state):
        for arm in kin.ARMS:
            mover, other = state.arm(arm), state.arm(mug_staging.other_arm(arm))
            for pitch, offset in ((90., 0.), (90., 45.), (75., -35.), (75., 35.)):
                angles = (pitch, yaw + offset, 0.)
                above = xyz - .075 * kin.orientation(*angles)[:, 0]
                path = ((above, angles, "auto"), (xyz, angles, "line"))
                if mug_staging.clear_path(arm, mover.joints, path, other.joints,
                                          self.robo.state(0).arm(arm).joints):
                    return True
        return False

    def next_branch(self, records, goal):
        for row in records:
            if row.tool == "locate" and row.ok:
                s, k = row.summary, row.kwargs
                self.remember(k.get("text_prompt", ""), k.get("camera", "cam_head"),
                              s.get("center_xyz"), s.get("top_z"), s.get("grasp_yaw"),
                              s.get("width_m"), row.index)
            elif row.tool == "grip" and row.ok:
                if row.kwargs.get("gripper") < 0 and self.holder == row.kwargs.get("arm"):
                    self.holder = None
                elif row.kwargs.get("gripper") > 0 and row.summary.get("holding"):
                    self.holder = row.kwargs.get("arm")
        if not self.focus:
            return None
        state = self.robo.state()
        status = self.helper.primitives.env.get_status()
        if state.truncated or status.get("step_limit", 800) - status["step"] < 55:
            return None
        if getattr(self, "match_motion_target", False):
            for row in reversed(records):
                if row.tool == "move_pose" and row.stateful and row.kwargs.get("gripper", 0) <= 0:
                    target = self.contact_target(point(row.kwargs.get("xyz")))
                    if target is not None and row.index >= target[-1]:
                        self.focus = target
                        break
        center, top, yaw, width, source = self.focus
        # The holder signal is only a grasp hypothesis; the extra view verifies it.
        if self.holder is not None and self.rack is not None:
            current = state.arm(self.holder)
            tcp = np.asarray(current.tcp_pos)
            if current.gripper >= tools.HOLD_MIN_OPENING and .012 <= np.linalg.norm(tcp - self.rack) <= .23:
                if len(self.looked) < 6 and not self.known(self.looked, center, "hang"):
                    self.looked.append(("hang", center.copy()))
                    return "hang_view", lambda: self.helper.inspect_mug(
                        [tcp.tolist(), self.rack.tolist()], arm=self.holder, phase="hang")
            return None
        if any(state.arm(name).gripper < .90 for name in kin.ARMS):
            return None
        arm = "left" if center[0] < 0 else "right"
        if len(self.looked) < 6 and not self.known(self.looked, center) and any(row.index >= source for row in records):
            return "grasp_view", lambda: self.inspect(center, top, arm, "grasp")

        moves = [row for row in records if row.index >= source and row.tool == "move_pose" and row.stateful]
        for row in moves:
            xyz = point(row.kwargs.get("xyz"))
            if (near_contact(xyz, center, top)
                    and (row.summary.get("blocked") or row.summary.get("ik_error"))):
                self.shortfalls.append((center.copy(), row))
        repeat = [row for target, row in self.shortfalls if np.linalg.norm(target - center) < .045]
        physical = [row for row in repeat if row.summary.get("blocked")]
        if not self.restage or not repeat or self.known(self.recovered, center):
            return None
        if status.get("step_limit", 800) - status["step"] < 120 or len(self.recovered) >= 2:
            return None
        if not physical:
            # Confirm local reach with both arms before treating IK refusals as
            # a workspace problem. One rejected pose never triggers staging.
            if not moves or len({tuple(row.kwargs.get(k) for k in ("arm", "pitch", "yaw"))
                                 for row in repeat}) < 2:
                return None
            xyz = point(repeat[-1].kwargs.get("xyz"))
            if self.direct_reachable(xyz, yaw, state):
                return None
        self.recovered.append(("grasp", center.copy()))
        arm = (physical or repeat)[-1].kwargs.get("arm", arm)
        return "restage", lambda: self.recover(arm, center, top, yaw, width)

    def after_cell(self, result, records, goal):
        paused = getattr(self, "paused_at", None)
        managed_pause = paused is not None and any(row.index == paused for row in records)
        self.paused_at = None
        if ((result.result.get("exception") and not managed_pause) or result.result.get("error")
                or result.result.get("episode_finished")):
            return result
        if managed_pause:
            result.result.pop("exception", None)
            result.result["cell_paused"] = "Blocked close approach; the remainder of the cell did not execute."
        branch = self.next_branch(records, goal)
        if branch is None:
            return result
        name, action = branch
        started = time.monotonic()
        native = self.helper.primitives.env
        before = native.get_status()["step"]
        try:
            report = action()
        except (OSError, RuntimeError, ValueError) as exc:
            report = {"status": "branch_error", "reason": str(exc)}
        finally:
            # These captures occurred after the ordinary executor assembled the cell result.
            displayed, self.kit._displayed = self.kit._displayed, []
        images = result.result.setdefault("images", [])
        slots = {}
        for index, image in enumerate(displayed):
            label = f"mug_execution_{len(images)}"
            slots[f"display_{index}"] = label
            images.append(label)
            result.images.append(_to_png(image))
        frames = (report.get("observation") or {}).get("frames", {})
        self.latest = {"branch": name, "goal": goal, "status": report["status"],
                       "native_steps": native.get_status()["step"] - before,
                       "elapsed_s": round(time.monotonic() - started, 3),
                       "views": {cam: slots.get(frame["display_label"]) for cam, frame in frames.items()}}
        if report["status"] == "staged":
            if getattr(self, "match_motion_target", False) and self.focus is not None:
                center = self.focus[0]
                self.targets = [t for t in self.targets if np.linalg.norm(t[0] - center) >= .045]
            self.focus = None
            self.latest["next"] = "Ground the same mug at its new location and plan the handle grip again."
            self.latest["pad_xy_m"] = report["pad_xy_m"]
        elif report.get("reason"):
            self.latest["reason"] = report["reason"]
        self.helper.phases.event("mug_execution", **self.latest)
        result.result["mug_execution"] = self.latest
        return result


def near_contact(xyz, center, top):
    return (xyz is not None and np.linalg.norm(xyz[:2] - center[:2]) < .085
            and kin.TABLE_Z + .015 < xyz[2] < top + .025)
