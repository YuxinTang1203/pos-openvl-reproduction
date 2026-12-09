"""Screen native RoboDojo grasp paths against HexaShell's measured scene."""

from functools import lru_cache
from itertools import product
import math

import numpy as np

from hexashell.motion.ik import TIP_CLEARANCE
from hexashell.vision.robotmask import finger_travel, load_model
from hexashell.vision.scene import solid_points

from .hosts import robodojo_kinematics as kin
from .relation_perception import convex_contact_gap


SWEEP_SAMPLE_M = .004


@lru_cache(maxsize=8)
def _finger_boxes(grasp_reach, opening=1.):
    """Conservative bounds of the two original X5 meshes in TCP coordinates."""
    model = load_model()
    boxes = []
    for part in model.parts:
        origin = model.finger_origins.get(part.link)
        if origin is None:
            continue
        travel = model.finger_axes[part.link] * finger_travel(opening)
        vertices = (part.verts.T + travel) @ origin[:3, :3].T + origin[:3, 3]
        vertices[:, 0] -= grasp_reach
        bounds = list(zip(vertices.min(axis=0), vertices.max(axis=0), strict=True))
        boxes.append(np.array(list(product(*bounds))))
    if len(boxes) != 2:
        raise ValueError("Two fully open X5 finger meshes are required to check a grasp")
    return np.stack(sorted(boxes, key=lambda box: box[:, 1].mean()))


@lru_cache(maxsize=4)
def _palm_boxes(grasp_reach):
    boxes = []
    for part in load_model().parts:
        if part.link == "link6" and part.link not in load_model().finger_origins:
            points = part.verts.T.copy()
            points[:, 0] -= grasp_reach
            bounds = zip(points.min(axis=0), points.max(axis=0), strict=True)
            boxes.append(np.array(list(product(*bounds))))
    if not boxes:
        raise ValueError("X5 hand mesh is required to check palm clearance")
    return np.stack(boxes)


def _points(solid):
    # Keep the collision proxy valid for extremely thin measured outlines.
    extent = np.maximum(np.asarray(solid.half) * 2, 1e-6)
    return solid_points(solid.center, extent, solid.heading, solid.round,
                        solid.bottom, max(solid.top, solid.bottom + 1e-6))


class GraspClearance:
    def __init__(self, rig, chains, solids, target_id, error_mm, *, check_palm=False, allow_tight=False):
        self.rig = rig
        self.chains = chains
        self.fingers = _finger_boxes(rig.grasp_reach)
        self.volumes = np.concatenate((self.fingers, _palm_boxes(rig.grasp_reach))) if check_palm else self.fingers
        self.check_palm = check_palm
        self.target_id = str(target_id)
        self.lower, self.upper = self.fingers.min(axis=1), self.fingers.max(axis=1)
        self.left_inner, self.right_inner = self.upper[0, 1], self.lower[1, 1]
        self.opening = min(rig.gripper.open_gap_m, self.right_inner - self.left_inner)
        error_m = float(error_mm or 0.) / 1000.
        # Target fit uses the measurement estimate. The table has its own clearance check.
        self.target_uncertainty = error_m if math.isfinite(error_m) and error_m > 0. else TIP_CLEARANCE
        self.target_margin = 0. if allow_tight else self.target_uncertainty
        self.reserve = max(TIP_CLEARANCE, self.target_uncertainty)
        self.solids = [(s, _points(s)) for s in solids]
        self.target = next((points for s, points in self.solids if str(s.id) == str(target_id)), None)

    def opening_at(self, reading):
        return min(self.opening, self.rig.gripper.gap(reading, False))

    def contact_offsets(self, rotation):
        """Sample within the footprint along a line perpendicular to the jaw closing direction."""
        offsets = [(0., 0.)]
        if self.target is None:
            return offsets
        jaw = rotation[:2, 1]
        across = np.array([-jaw[1], jaw[0]])
        if np.linalg.norm(across) < 1e-6:
            across = rotation[:2, 0].copy()
        across /= np.linalg.norm(across)
        outline = self.target[:len(self.target) // 2, :2]
        points = outline - outline.mean(axis=0)
        next_points = np.roll(points, -1, axis=0)
        side = points @ np.array([-across[1], across[0]])
        next_side = np.roll(side, -1)
        crosses = (side > 0.) != (next_side > 0.)
        fraction = side[crosses] / (side[crosses] - next_side[crosses])
        boundary = (points[crosses] + fraction[:, None] * (next_points - points)[crosses]) @ across
        for share in (.25, .5):
            offsets.extend(tuple(across * distance) for distance in np.sort(boundary) * share
                           if abs(distance) > self.reserve)
        return offsets

    def table_clear_contact_z(self, rotation):
        """Raise a tilted grasp enough to keep the lowest open finger above the table."""
        finger_bottom = float(np.min(self.fingers @ rotation[2]))
        return self.rig.table_z + TIP_CLEARANCE + self.reserve - finger_bottom

    def contact_clearance(self, pose, *, opening=1.):
        """Check the object's projection against both inner pads at the intended close pose."""
        if self.target is None:
            return {"reason": "missing_target_solid"}
        local = (self.target - pose[:3, 3]) @ pose[:3, :3]
        low, high = local.min(axis=0), local.max(axis=0)
        centre = (self.left_inner + self.right_inner) / 2
        available = self.opening_at(opening)
        jaw = available / 2 - max(centre - low[1], high[1] - centre)
        report = {"jaw_opening_m": round(available, 5), "jaw_clearance_m": round(float(jaw), 5),
                  "required_clearance_m": round(self.target_margin, 5),
                  "target_uncertainty_m": round(self.target_uncertainty, 5),
                  "required_opening_m": round(float(available - 2 * (jaw - self.target_margin)), 7)}
        if self.check_palm:
            span = float(high[1] - low[1])
            report["estimated_contact_span_m"] = span
            if span - 2 * self.reserve <= self.rig.gripper.gap(.01, False):
                return {**report, "reason": "minimum_closing_span_uncertain"}
        if jaw <= 0.:
            return {**report, "reason": "target_does_not_fit_open_jaws"}
        if jaw < self.target_margin:
            return {**report, "reason": "jaw_clearance_uncertain"}
        # The target must reach the pads along the approach and height axes.
        pad_min = self.lower.max(axis=0)
        pad_max = self.upper.min(axis=0)
        section = [0, 2]
        overlap = np.minimum(pad_max[section], high[section]) - np.maximum(pad_min[section], low[section])
        if np.any(overlap <= self.reserve):
            return {**report, "reason": "target_outside_finger_pads"}
        return report

    def close_clearance(self, pose):
        """Allow target contact by the pads, and check the entire closing sweep around them."""
        closed = _finger_boxes(self.rig.grasp_reach, 0.)
        sweep = np.concatenate((self.fingers, closed), axis=1) @ pose[:3, :3].T + pose[:3, 3]
        for finger in sweep:
            lower, upper = finger.min(axis=0), finger.max(axis=0)
            if (lower[0] <= self.rig.table_x[1] and upper[0] >= self.rig.table_x[0]
                    and lower[1] <= self.rig.table_y[1] and upper[1] >= self.rig.table_y[0]
                    and lower[2] < self.rig.table_z + TIP_CLEARANCE):
                return {"reason": "closing_sweep_hits_support"}
            for solid, obstacle in self.solids:
                if str(solid.id) != self.target_id and convex_contact_gap(finger, obstacle) <= self.reserve:
                    return {"reason": "closing_sweep_hits_measured_object", "obstacle_id": str(solid.id)}
        return {}

    def path_clearance(self, arm, start_joints, ways, *, closing=False):
        """Sample the native joint path and test the posed open-finger boxes."""
        chain = self.chains[arm]
        poses = [chain.grasp_pose(start_joints)]
        last = np.asarray(start_joints)
        radius = float(np.linalg.norm(self.volumes, axis=-1).max())
        for waypoint in ways:
            goal = chain.grasp_pose(waypoint)
            prior = poses[-1]
            travel = np.linalg.norm(goal[:3, 3] - prior[:3, 3])
            turn = math.radians(kin.rotation_error(goal[:3, :3], prior[:3, :3]))
            sections = max(1, math.ceil((travel + radius * turn) / SWEEP_SAMPLE_M))
            end = np.asarray(waypoint)
            poses.extend(chain.grasp_pose(last + (end - last) * (i / sections)) for i in range(1, sections))
            poses.append(goal)
            last = end
        fit = self.contact_clearance(poses[-1]) if closing else {}
        if fit.get("reason"):
            return fit
        if closing and self.check_palm:
            close_check = self.close_clearance(poses[-1])
            if close_check.get("reason"):
                return {**fit, **close_check}
        poses = np.asarray(poses)
        fingers = np.einsum("tij,fvj->tfvi", poses[:, :3, :3], self.volumes) + poses[:, None, None, :3, 3]
        # Include the sweep between adjacent samples so a thin part cannot fit through a sampling gap.
        if len(fingers) > 1:
            fingers = np.concatenate((fingers[:-1], fingers[1:]), axis=2)
        lower, upper = fingers.min(axis=2), fingers.max(axis=2)
        table = ((upper[..., 0] >= self.rig.table_x[0]) & (lower[..., 0] <= self.rig.table_x[1])
                 & (upper[..., 1] >= self.rig.table_y[0]) & (lower[..., 1] <= self.rig.table_y[1]))
        table_gap = float(np.min(lower[..., 2][table] - self.rig.table_z)) if table.any() else math.inf
        hits = np.argwhere(table & (lower[..., 2] < self.rig.table_z + TIP_CLEARANCE))
        first = None
        if hits.size:
            sample, finger = hits[0]
            distance = float(lower[sample, finger, 2] - self.rig.table_z)
            reason = "finger_path_hits_table" if distance <= 0. else "finger_path_too_close_to_table"
            first = (sample, {"reason": reason, "table_clearance_m": round(distance, 5),
                              "required_clearance_m": TIP_CLEARANCE})

        clearance = table_gap
        for solid, points in self.solids:
            margin = self.target_margin if str(solid.id) == self.target_id else self.reserve
            gap = np.maximum(lower - points.max(axis=0), points.min(axis=0) - upper).max(axis=-1)
            for sample, finger in np.argwhere(gap <= margin):
                if first is not None and sample >= first[0]:
                    break
                actual = convex_contact_gap(fingers[sample, finger], points)
                if actual <= margin:
                    reason = "finger_path_hits_measured_object" if actual <= 0. else "finger_path_too_close_to_object"
                    first = (sample, {"reason": reason, "obstacle_id": str(solid.id),
                                      "obstacle_label": solid.label, "clearance_m": round(actual, 5),
                                      "required_clearance_m": margin})
                    break
                gap[sample, finger] = actual
            clearance = min(clearance, float(gap.min()))
        if first is not None:
            return {**first[1], "path_segment": int(first[0])}
        return {**fit, "sweep_clearance_m": round(clearance, 5) if math.isfinite(clearance) else None}
