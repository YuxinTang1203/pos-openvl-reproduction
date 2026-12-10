"""Instance-bound tabletop grasping from calibrated RGB and SAM 3 masks."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass

import cv2
import numpy as np

from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight
from .hosts import robodojo_tools as tools

SHORT_LIFT_M = .040
PREGRASP_M = .085
MAX_WRIST_CORRECTION_M = .012


@dataclass(frozen=True)
class GraspTarget:
    query: str
    camera: str
    step: int
    center: tuple[float, float, float]
    top_z: float
    surface: np.ndarray
    views: int = 0
    note: str | None = None
    width: float | None = None
    instance_id: str | None = None


def bind(primitives, obs, camera, mask, query, center, top_z, step, *, view=None):
    """Freeze the selected mask as calibrated rays on the estimated top plane."""
    if view is None:
        view = tools._view(camera, tools._shown(obs))
    if view is None or np.asarray(mask).shape != view.shape:
        raise ValueError("The selected mask has no matching camera calibration")
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(top_z):
        raise ValueError("The selected target needs finite tabletop geometry")
    rows, cols = np.nonzero(mask)
    xy, valid = view.on_plane(rows, cols, top_z)
    if valid.sum() < 20:
        raise ValueError("The selected target has too few usable rays")
    if primitives.env.get_status().get("step") != step:
        raise ValueError("The selected target frame is stale")
    xy = xy[valid]
    return GraspTarget(query, camera, step, tuple(center), float(top_z),
                       np.column_stack((xy, np.full(len(xy), top_z))))


def projected_mask(view, points):
    rows, cols, depth = view.project(points)
    valid = (depth > .02) & (rows >= 0) & (cols >= 0)
    valid &= (rows < view.shape[0]) & (cols < view.shape[1])
    if valid.mean() < .65:
        return None
    pixels = np.rint(np.column_stack((cols[valid], rows[valid]))).astype(np.int32)
    region = np.zeros(view.shape, dtype=np.uint8)
    cv2.fillConvexPoly(region, cv2.convexHull(pixels), 1)
    return region.astype(bool) if region.sum() >= 20 else None


def iou(first, second):
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else 0.


def mask_chroma(obs, camera, mask):
    color = (tools._camera(obs, camera) or {}).get("color")
    if color is None:
        return None
    pixels = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if pixels.sum() < 30:
        return None
    lab = cv2.cvtColor(np.asarray(color)[..., :3], cv2.COLOR_RGB2LAB)
    return np.median(lab[pixels, 1:], axis=0)


def lift_appearance(obs, camera, rest, masks, carried_id, source):
    """Require agreement with the initial appearance and reject all plausible resting candidates."""
    if iou(rest, masks[carried_id]) >= .25:
        return None
    carried = mask_chroma(obs, camera, masks[carried_id])
    if carried is None:
        return None
    resting = [(mask, iou(rest, mask)) for j, mask in enumerate(masks) if j != carried_id]
    plausible = [mask_chroma(obs, camera, mask) for mask, overlap in resting if overlap >= .25]
    distances = [float(np.linalg.norm(r - source)) for r in plausible if r is not None]
    carry_distance = float(np.linalg.norm(carried - source))
    rest_distance = min(distances, default=None)
    allows_carry = (carry_distance <= 12 and len(distances) == len(plausible)
                    and (rest_distance is None or rest_distance >= max(20, carry_distance + 12)))
    return {"rest_overlap": max((overlap for _, overlap in resting), default=0.),
            "carry_chroma_distance": carry_distance, "rest_chroma_distance": rest_distance,
            "carry_chroma": carried.tolist(), "rest_candidate_chroma": [r.tolist() for r in plausible if r is not None],
            "supports_carry": bool(allows_carry)}


def associate(expected, candidates):
    """Accept one spatially supported mask or abstain on a competing instance."""
    if expected is None:
        return None, "out_of_view", 0.
    ranked = sorted(((iou(expected, mask), index) for index, mask in enumerate(candidates)),
                    reverse=True)
    if not ranked or ranked[0][0] < .25:
        return None, "no_match", float(ranked[0][0]) if ranked else 0.
    best_score, best = ranked[0]
    for score, index in ranked[1:]:
        if best_score - score >= .10:
            break
        if iou(candidates[best], candidates[index]) < .85:
            return None, "ambiguous", float(best_score)
    return best, "matched", float(best_score)


def observe(primitives, obs, camera, query):
    upstream = getattr(getattr(primitives, "multiview_provider", None), "lift_observation", None)
    if upstream is not None:
        return upstream(obs, camera, query)
    shown = tools._shown(obs)
    view = tools._view(camera, shown)
    cam = tools._camera(obs, camera)
    if view is None or not cam or cam.get("color") is None:
        return view, [], None
    robot = sight.robot_pixels(view, shown, own=tools._WRISTS.get(camera), scale=1.,
                               between=False)
    masks = []
    for item in primitives.sam3_client.segment_all(cam["color"], text_prompt=query, min_score=.2):
        if not item.found or item.mask is None:
            continue
        mask = np.asarray(item.mask, dtype=bool)
        if mask.shape == view.shape and 20 <= mask.sum() <= .45 * mask.size:
            masks.append(mask)
    return view, masks, robot


def expected_region(view, points, robot):
    if view is None or robot is None:
        return None
    expected = projected_mask(view, points)
    if expected is None or np.count_nonzero(expected & ~robot) < .40 * expected.sum():
        return None
    return expected & ~robot


def clean_masks(masks, robot):
    return [mask & ~robot if np.count_nonzero(mask & robot) <= .45 * mask.sum()
            else np.zeros_like(mask) for mask in masks]


def check_wrist_view(primitives, obs, target, camera):
    view, masks, robot = observe(primitives, obs, camera, target.query)
    expected = expected_region(view, target.surface, robot)
    masks = clean_masks(masks, robot) if robot is not None else []
    match, status, overlap = associate(expected, masks)
    report = {"camera": camera, "step": primitives.env.get_status()["step"],
              "status": status, "overlap": overlap, "delta_xy_m": [0., 0.]}
    if match is None:
        return report
    # A steep view supports XY correction on the top plane. For an oblique
    # view the mask still supports identity, but height error would bias XY.
    if view.rot[2, 2] < .65 or overlap < .40:
        return report
    before, after = (np.nonzero(mask) for mask in (expected, masks[match]))
    pixels = np.array([np.median(before, axis=1), np.median(after, axis=1)])
    xy, valid = view.on_plane(pixels[:, 0], pixels[:, 1], target.top_z)
    if valid.all():
        delta = xy[1] - xy[0]
        length = np.linalg.norm(delta)
        if length > MAX_WRIST_CORRECTION_M:
            report.update(status="correction_out_of_range", measured_delta_xy_m=delta.tolist())
        elif length >= .002:
            report["delta_xy_m"] = delta.tolist()
    return report


def wrist_check(primitives, target, arm):
    obs = tools._obs(primitives)
    first = check_wrist_view(primitives, obs, target, f"cam_{arm}_wrist")
    if first["status"] not in ("out_of_view", "no_match"):
        return first
    other = "left" if arm == "right" else "right"
    second = check_wrist_view(primitives, obs, target, f"cam_{other}_wrist")
    if second["status"] == "matched":
        return {**second, "first_wrist": first}
    return {**first, "alternate_wrist": second}


def carried_surface(surface, delta, rotation=None, start_tcp=None):
    if rotation is None:
        return surface + delta
    return (surface - start_tcp) @ rotation.T + start_tcp + delta


def frozen_surface(primitives, target, before_obs, camera):
    view, masks, robot = observe(primitives, before_obs, camera, target.query)
    start, status, overlap = associate(expected_region(view, target.surface, robot),
                                       clean_masks(masks, robot) if robot is not None else [])
    if start is None:
        return None, {"status": "unknown", "reason": "no_preclose_identity", "preclose": status}
    # Freeze the actual pre-close silhouette rather than tracking the original
    # box across a changed arm pose.
    rows, cols = np.nonzero(masks[start] & ~robot)
    xy, valid = view.on_plane(rows, cols, target.top_z)
    surface = np.column_stack((xy[valid], np.full(valid.sum(), target.top_z)))
    if len(surface) < 20:
        return None, {"status": "unknown", "reason": "insufficient_preclose_support"}
    return surface, {"preclose_overlap": overlap}


def lift_from_camera(primitives, target, before_obs, after_obs, camera, delta, holding,
                     *, rotation=None, start_tcp=None):
    surface, log = frozen_surface(primitives, target, before_obs, camera)
    if surface is None:
        return log
    carried = carried_surface(surface, delta, rotation, start_tcp)
    result = compare_lift_view(primitives, target, after_obs, camera, surface, carried, holding)
    if (isinstance(before_obs, dict) and result.get('competing_instances')
            and result.get('separated') and holding):
        view = tools._view(camera, tools._shown(before_obs))
        source_mask = projected_mask(view, surface) if view is not None else None
        source = mask_chroma(before_obs, camera, source_mask) if source_mask is not None else None
        if source is not None:
            resolved = compare_lift_view(primitives, target, after_obs, camera, surface, carried,
                                         holding, source_chroma=source)
            appearance = resolved.get('appearance') or {}
            # Positive identification of the competing rest candidate is required;
            # missed detection alone is not evidence for resolving two identities.
            if (resolved['status'] == 'confirmed' and appearance.get('supports_carry')
                    and appearance.get('rest_chroma_distance') is not None):
                result = {**resolved, 'identity_resolution': 'bound_source_appearance'}
    return {**result, **log}


def compare_lift_view(primitives, target, after_obs, camera, surface, carried, holding, *,
                      min_overlap=.25, allow_occluded_carry=False, source_chroma=None):
    """Test both poses against one RGB frame in a calibrated camera."""
    view, masks, robot = observe(primitives, after_obs, camera, target.query)
    rest_region = expected_region(view, surface, robot)
    carry_region = expected_region(view, carried, robot)
    mask_count = len(masks)
    masks = clean_masks(masks, robot) if robot is not None else []
    usable_count = sum(bool(mask.any()) for mask in masks)
    rest, rest_status, rest_iou = associate(rest_region, masks)
    carry, carry_status, carry_iou = associate(carry_region, masks)
    separated = rest_region is not None and carry_region is not None and iou(rest_region, carry_region) < .65
    same_candidate = rest is not None and rest == carry
    competing_instances = rest is not None and carry is not None and not same_candidate
    # A single mask can intersect both projections. Let a strong match win
    # by margin, but abstain when two distinct instances explain the outcome.
    carry_wins = carry_status == "matched" and (
        (rest_status == "no_match" and carry_iou - rest_iou >= .15)
        or (same_candidate and carry_iou >= .55 and carry_iou - rest_iou >= .25)
    )
    rest_wins = rest_status == "matched" and (
        (carry_status == "no_match" and rest_iou - carry_iou >= .15)
        or (same_candidate and rest_iou >= .55 and rest_iou - carry_iou >= .25)
    )
    decision = "unknown"
    if separated and holding and carry_wins and carry_iou >= min_overlap:
        decision = "confirmed"
    elif separated and rest_wins and rest_iou >= min_overlap:
        decision = "stationary"
    elif allow_occluded_carry and rest_status == "matched" and rest_iou >= .70 and carry_region is None:
        # Seeing the original instance at its rest pose is positive evidence
        # even when the fingers hide the distinct carry hypothesis.
        hidden = projected_mask(view, carried)
        if hidden is not None and iou(rest_region, hidden) < .35:
            decision = "stationary"
    candidates = {}
    if competing_instances:
        for key, index in (("rest", rest), ("carry", carry)):
            rows, cols = np.nonzero(masks[index])
            candidates[key] = {"median_rc": [float(np.median(rows)), float(np.median(cols))],
                               "area_px": len(rows)}
    appearance = None
    if source_chroma is not None and holding and separated and carry_status == "matched" and carry_iou >= .60:
        appearance = lift_appearance(after_obs, camera, rest_region, masks, carry, source_chroma)
        if appearance is not None and appearance["supports_carry"]:
            decision = "confirmed"
        elif decision == "confirmed":
            decision = "unknown"
    return {"status": decision,
            "rest": rest_status, "carry": carry_status,
            "rest_overlap": rest_iou, "carry_overlap": carry_iou, "separated": separated,
            "competing_instances": competing_instances, "competing_masks": candidates,
            "appearance": appearance, "text_masks": mask_count, "usable_text_masks": usable_count}


def verify_lift(primitives, target, before_obs, delta, holding, arm=None, staging_obs=None,
                *, rotation=None, start_tcp=None):
    if delta[2] < .025:
        return {"status": "unknown", "reason": "insufficient_tcp_lift"}
    obs = tools._obs(primitives)
    cameras = ["cam_head"]
    if arm is not None:
        other = "left" if arm == "right" else "right"
        cameras.extend((f"cam_{other}_wrist", f"cam_{arm}_wrist"))
    views = {}
    for camera in cameras:
        reading = lift_from_camera(primitives, target, before_obs, obs, camera, delta, holding,
                                   rotation=rotation, start_tcp=start_tcp)
        if staging_obs is not None and reading.get("reason") == "no_preclose_identity":
            earlier = lift_from_camera(primitives, target, staging_obs, obs, camera, delta, holding,
                                       rotation=rotation, start_tcp=start_tcp)
            reading = {**earlier, "reference": "pregrasp", "preclose": reading}
        views[camera] = reading
        conflicting = reading.get("separated") and reading.get("competing_instances")
        if reading["status"] != "unknown" or conflicting:
            break
    return {"status": reading["status"], "step": primitives.env.get_status()["step"],
            "views": views, "holding": bool(holding), "tcp_delta_m": delta.tolist()}


def verify_bound_short_lift(primitives, target, arm, start, end, close_holding):
    """Use the frozen target mask and measured fingers to classify a short lift."""
    start_tcp = np.asarray(start.tcp_pos, dtype=float)
    delta = np.asarray(end.tcp_pos, dtype=float) - start_tcp
    if delta[2] < .025:
        return {"status": "unknown", "reason": "insufficient_tcp_lift"}
    if not np.isfinite(end.gripper):
        return {"status": "unknown", "reason": "missing_postlift_opening"}
    holding = bool(end.gripper > tools.HOLD_MIN_OPENING)
    before, after = (kin.fk(arm, state.joints) for state in (start, end))
    rotation = after[:3, :3] @ before[:3, :3].T
    carried = carried_surface(target.surface, delta, rotation, start_tcp)
    obs = tools._obs(primitives)
    other = "right" if arm == "left" else "left"
    readings = {}
    for camera in ("cam_head", f"cam_{arm}_wrist", f"cam_{other}_wrist"):
        try:
            # If the carried projection is hidden, a rest-mask overlap alone
            # cannot distinguish a stationary object from a tilted or occluded one.
            reading = compare_lift_view(primitives, target, obs, camera, target.surface, carried, holding)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            reading = {"status": "unknown", "reason": type(exc).__name__}
        readings[camera] = reading
    votes = {reading["status"] for reading in readings.values()}
    status = "unknown"
    if "confirmed" in votes and "stationary" not in votes and close_holding is True and holding:
        status = "confirmed"
    if "stationary" in votes and "confirmed" not in votes:
        if close_holding is True and holding:
            status = "wrong_object"
        elif close_holding is False and not holding:
            status = "empty"
    return {"status": status, "identity_query": target.query, "identity_views": readings,
            "close_holding": close_holding, "postlift_holding": holding,
            "postlift_opening": float(end.gripper), "tcp_delta_m": delta.tolist()}


def execute(primitives, target, arm, contact, angles, move, grip, tcp, *,
            wrist=False, verify=False, lift_m=SHORT_LIFT_M):
    """One attempt. Motion callbacks use the native robot ledger or the evaluator."""
    contact = np.asarray(contact, dtype=float).copy()

    if arm not in kin.ARMS or contact.shape != (3,) or not np.isfinite(contact).all():
        raise ValueError("Expected an arm and finite contact XYZ")
    if (wrist or verify) and target is None:
        raise ValueError("Wrist and lift checks need the selected target binding")
    if target is not None and primitives.env.get_status().get("step") != target.step:
        raise ValueError("The selected target changed before the grasp started")
    approach = kin.orientation(*angles)[:, 0]
    pregrasp = contact - PREGRASP_M * approach
    if min(contact[2], pregrasp[2]) < kin.TABLE_Z + .002:
        raise ValueError("Grasp and pregrasp must be above the table")
    report = {"status": "approach_failed", "closed": False, "arm": arm}
    grip(-1)
    if not move(pregrasp, -1, "auto"):
        return report
    if wrist:
        try:
            check = wrist_check(primitives, target, arm)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            check = {"status": "unavailable", "error": str(exc)}
        report["wrist"] = check
        if check["status"] != "matched":
            report["status"] = "wrist_unconfirmed"
            return report
        contact[:2] += check["delta_xy_m"]
    staging_obs = tools._obs(primitives) if verify else None
    report["contact_xyz_m"] = contact.tolist()
    if not move(contact, -1, "line"):
        return report
    before_obs = tools._obs(primitives) if verify else None
    holding = grip(1)
    report["closed"] = True
    start = np.asarray(tcp(), dtype=float)
    reached = move(start + [0., 0., lift_m], 1, "line")
    delta = np.asarray(tcp(), dtype=float) - start
    report.update(status="lift_observed" if reached else "lift_incomplete",
                  holding=bool(holding), tcp_delta_m=delta.tolist())
    if verify:
        try:
            after = tools._obs(primitives)
            still_holding = tools._opening(after["state"], arm) >= tools.HOLD_MIN_OPENING
            evidence = verify_lift(primitives, target, before_obs, delta,
                                   holding and still_holding, arm, staging_obs)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            evidence = {"status": "unknown", "reason": str(exc)}
        report.update(status=evidence["status"], lift=evidence)
    return report


def install(adapter, *, hexashell=None):
    """Expose the transaction in the opt-in OpenVL fusion profile."""
    if not adapter._supports_locate_candidate():
        raise ValueError("sam3_grasp requires the native RGB-only RoboDojo backend")
    robo = adapter.kit.robo
    primitives = robo._backend.toolkit._primitives
    native_move, native_grip = robo.move_to, robo.set_gripper
    receipts = deque(maxlen=4)
    controller = None
    if hexashell is not None:
        from .hexashell_grasp import GraspController

        controller = GraspController(robo, hexashell)

    def publish(report, binding_id, candidate_number, step):
        report.update(binding_id=binding_id, candidate_number=candidate_number, source_step=step)
        receipts.append(deepcopy(report))
        adapter.event("sam3_grasp", **report)
        return report

    def grasp_candidate(binding_id, candidate_number, *, arm, pitch=90., yaw=None, roll=0.):
        """Check a current head-camera candidate, close once, and verify a short lift."""
        if arm not in kin.ARMS:
            raise ValueError("arm must be left or right")
        source, _, mask, _ = adapter._current_candidate(binding_id, candidate_number)
        if hexashell is None and source["camera"] != "cam_head":
            raise ValueError("Bind the tabletop instance in the current head camera")
        geometry = adapter.locate_candidate(binding_id, candidate_number)
        if controller is not None:
            report = (controller.grasp(geometry.instance_id, arm=arm, pitch=pitch, yaw=yaw, roll=roll)
                      if geometry.instance_id is not None else {"status": "no_geometry", "closed": False})
            return publish(report, binding_id, candidate_number, source["source_step"])
        if geometry.center_xyz is None or geometry.top_z is None:
            return publish({"status": "no_geometry", "closed": False}, binding_id,
                           candidate_number, source["source_step"])
        target = bind(primitives, tools._obs(primitives), source["camera"], mask,
                      adapter.groundings[binding_id]["query"], geometry.center_xyz,
                      geometry.top_z, source["source_step"])
        contact = [*target.center[:2], max(target.center[2], kin.TABLE_Z + .015)]
        angles = (pitch, (geometry.grasp_yaw or 0.) if yaw is None else yaw, roll)
        if not np.isfinite(angles).all():
            raise ValueError("Grasp orientation must be finite")

        def move(xyz, command, path):
            result = native_move(xyz.tolist(), arm=arm, gripper=command, path=path,
                                 pitch=angles[0], yaw=angles[1], roll=angles[2])
            return result.reached and not result.truncated

        report = execute(primitives, target, arm, contact, angles, move,
                         lambda command: native_grip(arm, command).holding,
                         lambda: robo.state().arm(arm).tcp_pos, wrist=True, verify=True)
        return publish(report, binding_id, candidate_number, target.step)

    robo.grasp_candidate = grasp_candidate
    adapter.kit._globals["grasp_candidate"] = grasp_candidate
    if controller is not None:
        from .hexashell_grasp import preview
        from .robodojo_xpl_rgb import ObjectSight

        def instance_key(instance_id):
            if isinstance(instance_id, ObjectSight):
                instance_id = instance_id.instance_id
            return str(instance_id) if isinstance(instance_id, (int, str)) and str(instance_id).isdigit() else None

        def plan_grasp(target, *, arm, pitch=90., yaw=None, roll=0., allow_tight=False):
            """Inspect the ranked grasp poses for a measured instance without moving either arm."""
            instance_id = instance_key(target)
            if instance_id is None:
                raise ValueError("Pass the result of robo.locate or its instance_id field.")
            return preview(robo, hexashell, instance_id, arm=arm, pitch=pitch, yaw=yaw, roll=roll,
                           allow_tight=allow_tight)

        def grasp_instance(instance_id, *, arm, pitch=90., yaw=None, roll=0., candidate_id=None, allow_tight=False):
            """Grasp a located instance, using the best current pose or a previewed candidate ID."""
            step = primitives.env.get_status()["step"]
            instance_id = instance_key(instance_id)
            if instance_id is None:
                return publish({"status": "no_geometry", "closed": False,
                                "reason": "Pass the result of robo.locate or its instance_id field."}, None, None, step)
            report = controller.grasp(instance_id, arm=arm, pitch=pitch, yaw=yaw, roll=roll,
                                      candidate_id=candidate_id, allow_tight=allow_tight)
            return publish(report, None, None, step)

        robo.plan_grasp = adapter.kit._globals["plan_grasp"] = plan_grasp
        robo.grasp_instance = adapter.kit._globals["grasp_instance"] = grasp_instance
        robo.verify_grasp = adapter.kit._globals["verify_grasp"] = controller.verify
    return receipts
