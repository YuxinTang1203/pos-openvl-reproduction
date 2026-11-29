"""Ground an instruction in visible faces, then execute its ordered contact groups."""
from io import BytesIO
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .hosts import robodojo_kinematics as kin, robodojo_tools as tools
from .task_relations import ask_image_json


def faces(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    output = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for bucket in range(6):
        mask = (hsv[..., 0] // 30 == bucket) & (hsv[..., 1] > 150) & (hsv[..., 2] > 85)
        clean = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_OPEN, kernel)
        _, labels, stats, centers = cv2.connectedComponentsWithStats(clean)
        for i, ((x, y, w, h, area), center) in enumerate(zip(stats[1:], centers[1:]), 1):
            if (min(x, y) <= 0 or min(w, h) < 8 or max(w, h) > 2.5 * min(w, h)
                    or not 60 <= area <= mask.size * .03 or area < .45*w*h):
                continue
            output.append(dict(rc=[round(center[1]), round(center[0])], mask=labels==i,
                               box=(int(x), int(y), int(w), int(h))))
    return sorted(output, key=lambda item: (item["rc"][1], item["rc"][0]))


def plan(rgb, regions, instruction):
    image = Image.fromarray(rgb).resize((rgb.shape[1]*2, rgb.shape[0]*2))
    draw = ImageDraw.Draw(image)
    for i, region in enumerate(regions):
        r, c = region["rc"]
        x = c*2 + 18
        y = r*2 + 26
        draw.line((c*2+5, r*2+6, x, y), fill="white", width=2)
        draw.rectangle((x-1, y-1, x+24, y+19), fill="black")
        draw.text((x+2, y), str(i), fill="white")
    buf = BytesIO()
    image.save(buf, format="PNG")
    value = ask_image_json(buf.getvalue(), f"""Instruction: {instruction}
Read the scene, including any visible text in its upright orientation. Small black labels
with leader lines are region IDs. Compile the entire instruction into an ordered list.
Supported actions: press a visible region for a positive integer number of full cycles,
and home both arms. Reuse the same ID each time the same region is requested.
Include every intermediate action in order. Return {{"steps":[{{"op":"press","id":0,"count":1}},
{{"op":"home"}}]}} with the actual IDs and counts. Return an empty list if unsupported or unclear.""")
    steps = value.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 32:
        return []
    total = 0
    for step in steps:
        if not isinstance(step, dict):
            return []
        if step == {"op":"home"}:
            continue
        if (step.get("op") != "press" or type(step.get("id")) is not int
                or not 0 <= step["id"] < len(regions) or type(step.get("count")) is not int
                or not 1 <= step["count"] <= 32):
            return []
        total += step["count"]
    return steps if 0 < total <= 64 else []


class FaceTravel:
    """Compare the visible lower silhouette across columns of a selected face."""
    def __init__(self, image, region):
        x, y, w, h = region["box"]
        self.crop = np.s_[max(0,y-6):y+h+9, max(0,x-3):x+w+3]
        mask = region["mask"][self.crop]
        lab = cv2.cvtColor(image[self.crop], cv2.COLOR_RGB2LAB).astype(float)
        self.color = np.median(lab[mask], axis=0)
        self.base = self.edge(lab)
        self.columns = mask.sum(axis=0) >= .5*h
        self.values = []

    def edge(self, lab):
        good = np.linalg.norm(lab-self.color, axis=2) < 32
        return np.max(np.where(good, np.arange(len(lab))[:,None], -1), axis=0)

    def update(self, image, lift_travel=None):
        lab = cv2.cvtColor(image[self.crop], cv2.COLOR_RGB2LAB).astype(float)
        edge = self.edge(lab)
        valid = self.columns & (edge >= 0) & (self.base >= 0)
        delta = edge[valid] - self.base[valid]
        delta = delta[np.abs(delta) <= 8]
        self.values.append(float(np.median(delta)) if len(delta) >= max(4, self.columns.sum()*.25) else None)

    def peak(self):
        return max((min(a,b) for a,b in zip(self.values,self.values[1:])
                    if a is not None and b is not None), default=0.)


def reachable_stroke(robo, arm, goal, surface_z):
    # At pitch 90 the fingertip extends below the commanded TCP. Check the
    # entire vertical approach, including the other arm links, with native IK.
    q = robo.state().arm(arm).joints
    home = robo.state(0).arm(arm).joints
    lowest = max(goal[2], kin.TABLE_Z + kin.TIP_OFFSET - kin.TCP_OFFSET + .003)
    for z in np.arange(lowest, surface_z+.001, .002):
        candidate = np.r_[goal[:2], z]
        target, _ = tools._target(arm, q, candidate, 90, 0, 0)
        ways, _, error, note = tools._plan(arm, q, target, "line", {arm: home})
        if ways and error is None and note is None:
            return candidate
    return None


def execute(guard, deadline, reachable=False, guarded=False, adaptive=False):
    robo = guard.robo
    rgb = robo.image("cam_head")
    regions = faces(rgb)
    steps = plan(rgb, regions, robo.state().task)
    log = guard.phases.event
    log("ordered_plan", steps=steps, candidates=[r["rc"] for r in regions])
    if not steps:
        return None
    points = {}
    for step in steps:
        if step["op"] == "press" and step["id"] not in points:
            i = step["id"]
            p = robo.back_project(*regions[i]["rc"])
            if p.surface != "object":
                return None
            points[i] = np.asarray(p.xyz)
    def stopped():
        return time.monotonic() >= deadline or robo.state().truncated

    active = None
    for step in steps:
        if stopped():
            return "budget"
        if step["op"] == "home":
            for arm in kin.ARMS:
                robo.set_gripper(arm, robo.OPEN)
            robo.home()
            active = None
            continue
        i = step["id"]
        point = points[i]
        # In the initial pose each arm is on its own side of the work surface.
        arm = min(kin.ARMS, key=lambda a: np.linalg.norm(np.asarray(robo.state(0).arm(a).tcp_pos)[:2]-point[:2]))
        if active and arm != active:
            robo.home(active)
        active = arm
        params = dict(arm=arm, gripper=robo.CLOSE, pitch=90, yaw=0, roll=0, path="line")
        up = point.copy()
        up[2] += .075
        down = point.copy()
        down[2] = max(kin.TABLE_Z+.012, point[2]-.035)
        approach = guard.native_move(up.tolist(), **{**params,"path":"auto"})
        if approach.ik_error or np.linalg.norm(np.subtract(approach.final_xyz,up)) > .018:
            log("ordered_incomplete", reason="approach", region=i)
            return "approach"
        if reachable:
            down = reachable_stroke(robo, arm, down, point[2])
            if down is None:
                return "no_feasible_stroke"
        for repetition in range(step["count"]):
            if stopped():
                return "budget"
            track = FaceTravel(rgb, regions[i])
            source = robo.state().step
            prior = getattr(guard.primitives, "contact_stop", None)
            previous_z = getattr(guard.primitives, "contact_slow_z", np.inf)
            if adaptive:
                guard.primitives.contact_slow_z = point[2] + .012
            if guarded:
                guard.primitives.contact_stop = lambda: track.peak() >= 2.
            try:
                pressing = guard.motion_with_frames(guard.native_move, down.tolist(), params, track)
            finally:
                if guarded:
                    guard.primitives.contact_stop = prior
                if adaptive:
                    guard.primitives.contact_slow_z = previous_z
            peak = track.peak()
            release = guard.motion_with_frames(guard.native_move, up.tolist(), params, track)
            track.update(robo.image("cam_head"))
            returned = track.values[-1]
            confirmed = (returned is not None and peak >= 1. and peak - returned >= 1.
                         and abs(returned) <= 1. and not release.ik_error
                         and release.final_xyz[2] - pressing.final_xyz[2] >= .02)
            log("ordered_stroke", source_step=source, after_step=robo.state().step, arm=arm,
                region=i, requested=step["count"], repetition=repetition+1, peak_px=peak,
                release_px=returned, confirmed=bool(confirmed), surface_xyz=point.tolist(),
                final_xyz=list(pressing.final_xyz), withdrawal_xyz=list(release.final_xyz))
            if not confirmed:
                return "unconfirmed"
    return "program_complete"
