"""Offline lift adjudication against evaluator-only positions and robot joints."""
from collections import Counter
import json

import numpy as np

from pyrualean.hosts import robodojo_kinematics as kin


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def tcp(frame, arm):
    return kin.tcp(kin.fk(arm, frame["joints"][arm]))


def evaluate_lift(frames, arm, source_step, before, after, anchor):
    if not all(step in frames for step in (source_step, before, after)):
        return {"truth": "unscored", "reason": "missing_evaluator_frame"}
    source, start, finish = (frames[s] for s in (source_step, before, after))
    found = sorted((float(np.linalg.norm(np.asarray(xyz) - anchor)), label)
                   for label, xyz in source["positions"].items() if label != "slot")
    if not found or found[0][0] > .11 or (len(found) > 1 and found[1][0] - found[0][0] < .018):
        return {"truth": "unscored", "reason": "ambiguous_evaluator_association"}
    label = found[0][1]
    pose0, pose1 = (kin.fk(arm, frame["joints"][arm]) for frame in (start, finish))
    tcp0, tcp1 = (kin.tcp(pose) for pose in (pose0, pose1))
    delta = tcp1 - tcp0
    target0, target1 = (np.asarray(r["positions"][label]) for r in (start, finish))
    target_delta = target1 - target0
    displacement = float(np.linalg.norm(target_delta))
    translation_drift = float(np.linalg.norm(target_delta - delta))
    rotation = pose1[:3, :3] @ pose0[:3, :3].T
    rigid_drift = float(np.linalg.norm(target1 - (tcp1 + rotation @ (target0 - tcp0))))
    if delta[2] < .030:
        truth = "unscored"
    elif (np.linalg.norm(target0 - tcp0) <= .11 and target_delta[2] >= .60 * delta[2]
          and min(translation_drift, rigid_drift) <= .025):
        truth = "carried"
    elif displacement <= .012:
        truth = "stationary"
    else:
        truth = "other_motion"
    return {"truth": truth, "evaluator_instance": label, "target_lift_mm": round(1000 * target_delta[2], 2),
            "target_displacement_mm": round(1000 * displacement, 2),
            "tcp_lift_mm": round(1000 * delta[2], 2),
            "translation_drift_mm": round(1000 * translation_drift, 2),
            "rigid_drift_mm": round(1000 * rigid_drift, 2)}


def baseline_attempts(calls, frames):
    """Use the same explicit close and achieved 35-mm short-lift trigger in both variants."""
    native, closed, attempts, residuals = 0, {}, [], []
    for row in calls:
        if not row["stateful"]:
            continue
        k, s = row["kwargs"], row["summary"]
        arm = k.get("arm")
        before, native = native, native + (row.get("env_steps") or 0)
        if arm not in kin.ARMS or before not in frames or native not in frames:
            continue
        if row["tool"] == "move_pose" and s.get("final_xyz") is not None and native != before:
            residuals.append(float(np.linalg.norm(np.asarray(s["final_xyz"]) - tcp(frames[native], arm))))
        if k.get("gripper") == -1 and native > before:
            closed.pop(arm, None)
        if row["tool"] == "grip" and k.get("gripper") == 1 and s.get("holding") is not None:
            closed[arm] = before, bool(s["holding"])
        if row["tool"] != "move_pose" or arm not in closed or native <= before:
            continue
        start, holding = closed[arm]
        point = tcp(frames[start], arm)
        if (tcp(frames[native], arm) - point)[2] >= .035:
            truth = evaluate_lift(frames, arm, start, start, native, point)
            attempts.append({**truth, "arm": arm, "before_native_step": start,
                             "after_native_step": native, "gripper_holding": holding})
            del closed[arm]
    if residuals and np.percentile(residuals, 90) > .012:
        return [], "ledger_to_evaluator_alignment_failed"
    return attempts, None


def summary_for(rows, field):
    counts = Counter()
    for row in rows:
        if row["truth"] == "unscored":
            counts["unscored"] += 1
            continue
        value = row.get(field)
        if value is None or value in ("unknown", "absent"):
            counts["unknown"] += 1
            counts["unknown_carried" if row["truth"] == "carried" else "unknown_not_carried"] += 1
            continue
        if field == "gripper_holding":
            predicted = value is True
        else:
            # Stationarity is a distinct claim. Other motion does not verify it.
            if value == "stationary" and row["truth"] == "other_motion":
                counts["incorrect_stationary"] += 1
            predicted = value == "confirmed"
        truth = row["truth"] == "carried"
        counts[("T" if predicted == truth else "F") + ("P" if predicted else "N")] += 1
    return dict(counts)


def score_active_view(frames, lift, result):
    view = lift.get("active_view")
    if not view:
        return None
    capture = view.get("capture_step")
    verdict = {"confirmed": "carried", "stationary": "stationary"}.get(view.get("reading", {}).get("status"))
    instance = result.get("evaluator_instance")
    if capture is None:
        return {**view, "assessment": "motion_without_capture" if view["native_steps"] else "not_moved"}
    if result["truth"] == "unscored" or instance is None or capture not in frames:
        return {**view, "assessment": "unscored"}
    original = frames[lift["after_native_step"]]["positions"][instance]
    captured = frames[capture]["positions"][instance]
    final = frames.get(view.get("end_step"), frames[capture])["positions"][instance]
    drift = max(float(np.linalg.norm(np.subtract(original, moment))) for moment in (captured, final))
    if drift > .012:
        assessment = "scene_changed"
    elif not view["accepted"]:
        assessment = "still_unknown"
    else:
        assessment = "correct_conversion" if verdict == result["truth"] else "incorrect_conversion"
    return {**view, "assessment": assessment, "target_drift_mm": round(1000 * drift, 2)}


def score(folder):
    calls = records(folder / "calls.jsonl")
    events = records(folder / "observation_phases/events.jsonl")
    requests = [r for r in records(folder / "openai_events.jsonl") if r.get("type") == "request"]
    frames = {r["step"]: r for r in records(folder / "bench/native-feedback-truth.jsonl")}
    attempts, error = baseline_attempts(calls, frames) if frames else ([], "truth_unavailable")
    observations, view_checks = [], []
    for e in events:
        if e["type"] != "interaction_perception":
            continue
        if e["anchor_xyz_m"] is None:
            # Missing runtime identity is a coverage failure. The nearest
            # evaluator object must not be presented as the selected target.
            observations.append({"truth": "unscored", **e})
            continue
        result = evaluate_lift(frames, e["arm"], e["source_step"], e["preclose_native_step"],
                               e["after_native_step"], e["anchor_xyz_m"])
        observations.append({**result, **e})
        active = score_active_view(frames, e, result)
        if active:
            view_checks.append({"truth": result["truth"], "arm": e["arm"], "target": e["target"], **active})
    eligibility = {(row["arm"], row["before_native_step"]) for row in attempts}
    covered = {(row["arm"], row["preclose_native_step"]) for row in observations}
    close_styles = Counter()
    commands = {}
    for row in calls:
        arm, grip = row["kwargs"].get("arm"), row["kwargs"].get("gripper")
        if not row["stateful"] or not row.get("env_steps") or arm not in kin.ARMS:
            continue
        if grip == -1:
            commands[arm] = -1
        elif grip == 1:
            if row["tool"] == "grip":
                close_styles["explicit_grip"] += 1
            elif row["tool"] == "move_pose" and commands.get(arm) != 1:
                close_styles["close_in_motion"] += 1
            commands[arm] = 1
    exact = Counter()
    for row in observations:
        predicted = {"confirmed": "carried", "stationary": "stationary"}.get(row["status"])
        if row["anchor_xyz_m"] is None:
            exact["no_binding"] += 1
        elif row["truth"] == "unscored":
            exact["unscored"] += 1
        elif predicted is None:
            exact["unknown"] += 1
        else:
            exact["correct" if row["truth"] == predicted else "incorrect"] += 1
    return dict(model_requests=len(requests), model_wait_s=round(sum(r.get("latency_s") or 0.
                                                                       for r in requests), 2),
                recovery_events=[e for e in events if e["type"] == "interaction_recovery"],
                scoring_error=error, gripper_feedback_counts=summary_for(attempts, "gripper_holding"),
                explicit_lifts=attempts, rgb_feedback_counts=summary_for(observations, "status"),
                paired_gripper_feedback_counts=summary_for(observations, "gripper_holding"),
                exact_rgb_feedback=dict(exact), close_commands=dict(close_styles),
                rgb_feedback=observations, explicit_lifts_without_rgb=len(eligibility - covered),
                active_view_counts=dict(Counter(view["assessment"] for view in view_checks)),
                active_view_checks=view_checks,
                final_insertion_checks=frames[max(frames)].get("seated") if frames else None,
                outcome_checks=dict(Counter(e["outcome"]["kind"] for e in events
                                            if e["type"] == "physical_outcome")),
                raw_evaluator_steps=max(frames, default=0))
