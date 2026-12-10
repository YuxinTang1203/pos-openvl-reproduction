"""Bounded grasp-pose proposals using the native X5 TCP and measured scene."""

from collections import Counter
from hashlib import blake2b
import math
from time import perf_counter

import numpy as np

from .geometry_program import local_surface_center
from .hosts import robodojo_kinematics as kin, robodojo_tools as tools
from .sam3_grasp import PREGRASP_M

UNCERTAIN_CONTACT = frozenset({"jaw_clearance_uncertain", "minimum_closing_span_uncertain",
                               "target_outside_finger_pads", "missing_target_solid"})


def tcp_pose(xyz, angles):
    pose = np.eye(4)
    pose[:3, :3] = kin.orientation(*angles)
    pose[:3, 3] = xyz
    return pose


def native_leg(state, start_state, arm, xyz, angles, path, clearance, *, closing=False):
    """Run the executor's dry planner and reject its approximate-IK alternative."""
    starts = {side: start_state.arm(side).joints for side in kin.ARMS}
    q = state.arm(arm).joints
    goal = tcp_pose(xyz, angles)
    ways, taken, reason, note = tools._plan(arm, q, goal, path, starts)
    if not ways or note:
        return None, reason or note or "no_path"
    reached = tools._pose_of(arm, ways[-1])
    if (np.linalg.norm(reached[:3, 3] - goal[:3, 3]) > tools.ARRIVE_M
            or kin.rotation_error(reached[:3, :3], goal[:3, :3]) > tools.ARRIVE_DEG):
        return None, "pose_tolerance"
    report = clearance.path_clearance(arm, q, ways, closing=closing)
    return (taken, None) if not report.get("reason") else (None, report["reason"])


def region(value):
    bounds = np.asarray(value, dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
        raise ValueError("Regions require finite world [[min_x,min_y,min_z],[max_x,max_y,max_z]]")
    return bounds


def within(xyz, bounds):
    return bool(np.all(bounds[0] <= xyz) and np.all(xyz <= bounds[1]))


def precheck_candidate(robo, provider, candidate, measurement):
    clearance = provider.grasp_clearance(candidate["instance_id"], measurement.get("error_estimate_mm"))
    if clearance.target is None:
        return "DIAGNOSTIC_ONLY", {"reason": "measured_collision_proxy_unavailable"}
    arm = candidate["arm"]
    if provider.host.driver.squeezing(arm):
        return "REJECTED", {"reason": "gripper_in_use"}
    initial = robo.state(0)
    starts = {side: initial.arm(side).joints for side in kin.ARMS}
    report = tools.check_grasp_approach(arm, robo.state().arm(arm).joints, starts,
        np.asarray(candidate["pregrasp_pose_world_tcp"]), np.asarray(candidate["pose_world_tcp"]),
        clearance, exact=True)
    if report.get("reason"):
        status = "DIAGNOSTIC_ONLY" if report["reason"] in UNCERTAIN_CONTACT else "REJECTED"
        return status, report
    sweep = report.get("sweep_clearance_m")
    margin = report["jaw_clearance_m"] - report["required_clearance_m"]
    if sweep is None or math.isnan(sweep) or not math.isfinite(margin):
        return "DIAGNOSTIC_ONLY", {"reason": "clearance_unavailable"}
    if min(margin, sweep) < candidate["min_clearance_m"]:
        return "REJECTED", {"reason": "clearance_constraint"}
    return "READY", report


def sample_proposals(robo, provider, identity, record, options, constraints):
    measurement, reference = record["measurement"], record["reference"]
    report = dict(feasible=[], deferred=[], diagnostics=[], rejection_summary={}, raw_samples=0, expensive_checks=0)
    if record["attachment"] != "FREE":
        return {**report, "status": "STATE_STALE", "missing": ["free_target"]}
    if reference is None or measurement.get("support") != "table":
        return {**report, "status": "INSUFFICIENT_GEOMETRY", "missing": ["table_support"]}
    error = measurement.get("error_estimate_mm")
    height = measurement.get("height_m")
    if error is None or height is None or not np.isfinite([error, height]).all() or error < 0 or height <= 0:
        return {**report, "status": "INSUFFICIENT_GEOMETRY", "missing": ["extent_uncertainty"]}
    warning = (measurement.get("height_guess") or "").lower()
    if "roughly" in warning or "part of it" in warning or any(
            "does not fit" in str(note) for note in measurement.get("notes", ())):
        return {**report, "status": "INSUFFICIENT_GEOMETRY", "missing": ["consistent_outline"]}
    local = record.get("local") or {}
    derived = record.get("derived", {}).get(None, {})
    surface = derived.get("surface_points")
    patch = local_surface_center(surface["value"]) if surface else None
    contact_evidence = derived.get("contact_center")
    have_local = patch is not None or local.get("status") == "ok"
    if (constraints.get("require_local_geometry") or height <= 2 * error / 1000.) and not have_local:
        return {**report, "status": "INSUFFICIENT_GEOMETRY", "missing": ["local_surface"]}
    if len(record["frames"]) < 2:
        return {**report, "status": "INSUFFICIENT_GEOMETRY", "missing": ["second_associated_view"]}

    state = robo.state()
    preferred = constraints.get("arm", "left")
    candidates_arms = (preferred,) if "arm" in constraints else kin.ARMS
    arms = [arm for arm in candidates_arms if not provider.host.driver.squeezing(arm)]
    if not arms:
        return {**report, "status": "NO_FEASIBLE_GRASP", "missing": ["free_gripper"]}
    yaw = constraints.get("yaw", measurement.get("grasp_yaw"))
    angles = (constraints.get("pitch", 90.), 0. if yaw is None else yaw, constraints.get("roll", 0.))
    axis = derived.get("axis") if "yaw" not in constraints and angles[2] % 180. == 0. else None
    axis_yaw = None
    if axis is not None:
        direction = np.asarray(axis["value"], dtype=float)
        if np.linalg.norm(direction[:2]) >= .95:
            # For the native roll-zero grip, yaw is parallel to the jaw axis.
            # Close across the independently supported long axis.
            axis_yaw = float(np.degrees(np.arctan2(direction[1], direction[0])) + 90.)
    if not np.isfinite(angles).all():
        raise ValueError("Grasp angles must be finite")
    clearance = provider.grasp_clearance(identity, error)
    if clearance.target is None:
        return {**report, "status": "CHECK_UNAVAILABLE", "missing": ["measured_collision_proxy"]}
    contact = [*reference.center[:2], max(reference.center[2], clearance.rig.table_z + .015)]
    higher_z = (reference.center[2] + reference.top_z) / 2.
    higher = [*contact[:2], higher_z] if higher_z > contact[2] + .002 else None
    extra = []
    if have_local:
        center = patch if patch is not None else np.asarray(local["xyz_m"])
        extra.append([*center[:2], min(reference.top_z, max(contact[2], float(center[2] - height / 4.)))])
    program_contact = contact_evidence["value"] if contact_evidence else None
    if program_contact is not None and any(
            np.linalg.norm(np.subtract(program_contact, known)) <= .003
            for known in (contact, higher, *extra) if known is not None):
        program_contact = None
    desired = region(constraints["target_region"]) if "target_region" in constraints else None
    avoided = tuple(region(value) for value in constraints.get("avoid_regions", ()))
    min_margin = float(constraints.get("min_clearance_m", 0.))
    if not math.isfinite(min_margin) or min_margin < 0:
        raise ValueError("min_clearance_m must be finite and non-negative")

    started = perf_counter()
    planned = tools.preview_grasp_path(state, robo.state(0), contact, arms=arms, angles=angles,
        approach_m=PREGRASP_M, clearance=clearance, higher_contact=higher, extra_contacts=tuple(extra),
        max_raw=options.max_raw_candidates, max_plans=options.max_expensive_checks, axis_yaw=axis_yaw,
        program_contact=program_contact,
        program_contact_max_z=contact_evidence.get("max_supported_z_m") if program_contact is not None else None)
    report.update(raw_samples=planned["raw_samples"], expensive_checks=planned["expensive_checks"],
                  planning_seconds=perf_counter() - started)
    counts = Counter(c.get("reason") or c["failed_stage"] for c in planned["candidates"])
    has_motion_failures = any(c["failed_stage"] != "jaw_fit" for c in planned["candidates"])
    for candidate in planned["candidates"]:
        reason = candidate.get("reason") or candidate["failed_stage"]
        status = "DIAGNOSTIC_ONLY" if reason in UNCERTAIN_CONTACT else "REJECTED"
        report["diagnostics"].append({**candidate, "candidate_status": status, "executable": False})
    for candidate in (*planned["feasible"], *planned["deferred"]):
        checked = "path" in candidate
        xyz, candidate_angles = candidate["contact_xyz"], candidate["angles_deg"]
        margin = candidate["jaw_clearance_m"] - candidate["required_clearance_m"]
        sweep = candidate.get("sweep_clearance_m")
        reason, status = None, "REJECTED"
        if (desired is not None and not within(xyz, desired)) or any(within(xyz, box) for box in avoided):
            reason = "target_region_constraint"
        elif constraints.get("require_local_geometry") and not candidate.get("local_geometry"):
            reason, status = "local_support_constraint", "DIAGNOSTIC_ONLY"
        elif not math.isfinite(margin) or (checked and (sweep is None or math.isnan(sweep))):
            reason, status = "clearance_unavailable", "DIAGNOSTIC_ONLY"
        elif margin < min_margin or (sweep is not None and sweep < min_margin):
            reason = "clearance_constraint"
        if reason:
            counts[reason] += 1
            report["diagnostics"].append({**candidate, "candidate_status": status, "reason": reason,
                                          "executable": False})
            continue
        pose = tcp_pose(xyz, candidate_angles)
        hover = tcp_pose(candidate["pregrasp_xyz"], candidate_angles)
        fingerprint = (record.get("episode_id"), identity, record["version"], candidate["arm"], xyz,
                       candidate_angles, min_margin)
        candidate_id = blake2b(repr(fingerprint).encode(), digest_size=12).hexdigest()
        support = 1. if candidate.get("local_geometry") else .5
        score = dict(contact_support=support, clearance=min(1., min(margin, sweep)/.02) if checked else 0.,
                     extent_quality=max(0., 1. - 2 * error / (1000. * height)),
                     motion_cost=1. / (1. + candidate["planned_steps"] / 25.) if checked else 0.)
        verification = "PASS" if checked else "UNKNOWN"
        trace = {}
        if candidate.get("uses_geometry_axis"):
            trace["geometry_axis_evidence_id"] = axis["evidence_id"]
        if candidate.get("uses_geometry_contact"):
            trace["geometry_contact_evidence_id"] = contact_evidence["evidence_id"]
        if candidate.get("local_geometry") and patch is not None:
            trace["geometry_surface_evidence_id"] = surface["evidence_id"]
        report["feasible" if checked else "deferred"].append({**candidate, **trace, "candidate_id": candidate_id,
            "instance_id": identity, "min_clearance_m": min_margin,
            "state_version": record["version"], "frame": "world", "pose_world_tcp": pose.tolist(),
            "pose_world_grasp": pose.tolist(), "pregrasp_pose_world_tcp": hover.tolist(),
            "approach_direction_world": pose[:3, 0].tolist(), "closing_direction_world": pose[:3, 1].tolist(),
            "estimated_contact_span_m": candidate.get("estimated_contact_span_m"), "contact_points_world": None,
            "geometry_grade": "VERIFIED_LOCAL" if candidate.get("local_geometry") else "COARSE_HYPOTHESIS",
            "uncertainty": dict(type="hexashell_heuristic_bound", meters=error/1000., calibrated=False),
            "checks": dict(identity="PASS", jaw_fit="PASS", native_ik=verification, native_path=verification,
                           measured_scene_clearance=verification, unobserved_scene="UNKNOWN"),
            "score_components": score, "rank_score": sum(score.values()) / len(score),
            "candidate_status": "READY" if checked else "NEEDS_NATIVE_PRECHECK", "executable": checked})
    report["rejection_summary"] = dict(counts)
    if axis is not None:
        report["program_axis"] = {
            "evidence_id": axis["evidence_id"],
            "proposed_yaw_deg": axis_yaw,
            "raw_samples": planned.get("axis_samples", 0),
            "default_yaw_deg": float(angles[1]),
            "ready_before_dedup": sum(c.get("uses_geometry_axis", False) for c in report["feasible"]),
            "pending_before_dedup": sum(c.get("uses_geometry_axis", False) for c in report["deferred"]),
            "rejected": sum(c.get("uses_geometry_axis", False) for c in report["diagnostics"]),
        }
    if contact_evidence is not None:
        rejected = [c for c in report["diagnostics"] if c.get("uses_geometry_contact")]
        report["program_contact"] = {
            "evidence_id": contact_evidence["evidence_id"],
            "sampled": program_contact is not None,
            "ready_before_dedup": sum(c.get("uses_geometry_contact", False) for c in report["feasible"]),
            "pending_before_dedup": sum(c.get("uses_geometry_contact", False) for c in report["deferred"]),
            "rejected": dict(Counter(c.get("reason") or c.get("failed_stage") for c in rejected)),
        }
    for group in ("feasible", "deferred"):
        report[group].sort(key=lambda c: c["rank_score"], reverse=True)
    if report["feasible"] or report["deferred"]:
        return {**report, "status": "OK" if report["feasible"] else "NEEDS_NATIVE_PRECHECK", "missing": []}
    if counts["clearance_unavailable"]:
        return {**report, "status": "CHECK_UNAVAILABLE", "missing": ["clearance"]}
    if not has_motion_failures and (counts["jaw_clearance_uncertain"] or counts["local_support_constraint"]
                                   or counts["minimum_closing_span_uncertain"]
                                   or counts["target_outside_finger_pads"]):
        return {**report, "status": "INSUFFICIENT_GEOMETRY", "missing": ["jaw_contact_clearance"]}
    return {**report, "status": "NO_FEASIBLE_GRASP", "missing": []}


def diverse(candidates, top_k, excluded):
    selected = []
    for candidate in candidates:
        if candidate["candidate_id"] in excluded:
            continue
        pose = np.asarray(candidate["pose_world_tcp"])
        for old in selected:
            other = np.asarray(old["pose_world_tcp"])
            if (candidate["arm"] == old["arm"] and np.linalg.norm(pose[:3, 3] - other[:3, 3]) < .004
                    and kin.rotation_error(pose[:3, :3], other[:3, :3]) < 12.):
                break
        else:
            selected.append(candidate)
            if len(selected) == top_k:
                break
    return selected
