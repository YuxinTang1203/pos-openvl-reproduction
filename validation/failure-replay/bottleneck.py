"""Independently substitute contact point, approach, or feedback in archived RoboDojo actions."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import traceback

import numpy as np

from replay import AppLauncher, Motion, ROOT, make_environment, plain, pose, score


@dataclass(frozen=True)
class Checkpoint:
    archive: str
    contact_call: int
    last_call: int
    target: str
    kind: str
    reference: str


CASES = {
    "general_pickup": Checkpoint("precision-active-view-ab/general_pickup-7/on",
                                 25, 27, "target", "grasp", "cell_003.py"),
    "stack_blocks": Checkpoint("precision-active-view-ab/stack_blocks-1/on",
                               28, 32, "block_2", "grasp", "cell_004.py"),
    "press_by_number": Checkpoint("verified-action-cross-task/press_by_number-1/verified",
                                  16, 17, "button0", "press", "cell_009.py"),
    "general_pickup_low": Checkpoint("verified-action-cross-task/general_pickup-7/verified",
                                     36, 36, "target", "grasp", "cell_023.py"),
}
MODES = ("baseline", "landmark", "approach", "feedback")


def records(folder):
    return [row for row in map(json.loads, (folder / "calls.jsonl").read_text().splitlines())
            if row["stateful"]]


def fingerprint(env, motion, target):
    state = motion.bridge.get_obs()["state"]
    return {
        "tcp_xyz_m": {arm: motion.tcp(arm).tolist() for arm in motion.tools.ARMS},
        "joints": {arm: list(map(float, motion.tools._joints(state, arm)))
                   for arm in motion.tools.ARMS},
        "target_pose": [part.tolist() for part in pose(env, target)],
        "native_steps": int(env.take_action_cnt[0]),
    }


def contact_point(env, case, params):
    manager = env.scene_manager.layout_manager
    name = manager.get_instance_name(0, label=case.target)
    if case.kind == "press":
        # Keep the requested penetration. The functional landmark here is the cap axis in XY.
        xyz = pose(env, case.target)[0]
        xyz[2] = params["xyz"][2]
    else:
        from controlled import geometry

        xyz, _, _ = geometry(env, name)
        from pyrualean.hosts import robodojo_kinematics as kin

        # Use the object's jaw midpoint with a 15 mm minimum height above the table.
        xyz[2] = max(kin.TABLE_Z + .015, xyz[2])
    return xyz


def approach_candidate(motion, params):
    tools = motion.tools
    arm = params["arm"]
    q = tools._joints(motion.bridge.get_obs()["state"], arm)
    _, (pitch, yaw, roll) = tools._target(
        arm, q, params["xyz"], params.get("pitch"), params.get("yaw"), params.get("roll"))
    # Local search around the policy orientation. Rank by joint travel using only
    # robot kinematics/table clearance; the point, arm, and grip command stay fixed.
    choices = []
    home_joints = motion.commands["move_pose"].args[1]
    for dp, dy in ((-12, 0), (12, 0), (-24, 0), (24, 0), (0, -30), (0, 30), (-12, -45),
                   (-12, 45), (0, -90), (0, 90), (0, 0)):
        candidate = dict(params, pitch=float(np.clip(pitch + dp, 45., 90.)),
                         yaw=yaw + dy, roll=roll, path="auto")
        target, _ = tools._target(arm, q, candidate["xyz"], candidate["pitch"], candidate["yaw"], roll)
        ways, path, failure, note = tools._plan(arm, q, target, "auto", home_joints)
        if ways and failure is None and note is None:
            if (candidate["pitch"], candidate["yaw"]) == (pitch, yaw) and (
                    path == params.get("path") or params.get("path") == "auto"):
                continue
            # Prefer a Cartesian approach to the contact point when it is available.
            travel = float(np.sum(np.linalg.norm(np.diff([q, *ways], axis=0), axis=1)))
            choices.append((path != "line", travel, candidate, path))
    if not choices:
        return params, {"candidate_found": False}
    _, travel, candidate, path = min(choices, key=lambda entry: entry[:2])
    return candidate, {"candidate_found": True, "planned_path": path,
                       "joint_travel_rad": travel, "feasible_candidates": len(choices)}


def button_ratio(env, label):
    manager = env.scene_manager.layout_manager
    name = manager.get_instance_name(0, label=label)
    meta = manager.get_instance_metadata(inst_name=name, env_idx=0)
    joint = meta["passive"]["functional"]["press"]["parent_joint"]
    if isinstance(joint, list):
        joint, = joint
    obj = manager.get_scene_object(inst_name=name, env_idx=0)
    info = obj.get_joint_info(joint)
    position, low, high = (float(plain(info[key])[0]) for key in ("position", "lower", "upper"))
    return (position - low) / (high - low)


def watch_button(env, motion, label):
    ratios = []
    bridge_step = motion.bridge.step

    def sample_button(action):
        result = bridge_step(action)
        ratios.append(button_ratio(env, label))
        return result

    motion.bridge.step = sample_button
    return ratios


def press_count_audit(env, case, calls, layout):
    env.reset(seed=[layout])
    env.is_episode_end = lambda: False
    env.run_reward()
    motion = Motion(env)
    ratios = watch_button(env, motion, case.target)
    cycles = []
    start = button_ratio(env, case.target)
    # The archived cell calls hover, descent, and retreat in each of eight cycles.
    press_calls = [row for row in calls if 15 <= row["index"] <= 38]
    assert len(press_calls) == 24
    for offset, row in enumerate(press_calls):
        item = motion.execute(row["tool"], row["kwargs"])
        if offset % 3 == 1:
            descent = item
        if offset % 3 != 2:
            continue
        end = button_ratio(env, case.target)
        cycles.append({
            "descent_call": row["index"] - 1,
            "start_ratio": start, "minimum_ratio": min(ratios, default=start), "end_ratio": end,
            "reached": descent["result"].get("reached"), "blocked": descent["result"].get("blocked"),
            "counted_by_archived_loop": True,
            "valid_cycle": start > .9 and min(ratios, default=start) < .5 and end > .9,
        })
        ratios.clear()
        start = end
    return {"layout": layout, "button": case.target, "cycles": cycles,
            "archived_count": len(cycles), "true_count": sum(row["valid_cycle"] for row in cycles),
            "count_if_reached": sum(bool(row["reached"]) for row in cycles)}


def run(env, case, mode, archive, calls, layout):
    env.reset(seed=[layout])
    env.is_episode_end = lambda: False
    env.run_reward()
    if hasattr(env, "get_score"):
        env.get_score()
    motion = Motion(env)
    prefix = [row for row in calls if row["index"] < case.contact_call]
    for row in prefix:
        motion.execute(row["tool"], row["kwargs"])

    before = fingerprint(env, motion, case.target)
    contact, *remaining = [row for row in calls if case.contact_call <= row["index"] <= case.last_call]
    assert contact["tool"] == "move_pose"
    original = contact["kwargs"]
    oracle = contact_point(env, case, original)
    changed = original
    approach = None
    if mode == "landmark":
        changed = dict(original, xyz=oracle.tolist())
    elif mode == "approach":
        changed, approach = approach_candidate(motion, original)

    ratios = []
    if case.kind == "press":
        ratios = watch_button(env, motion, case.target)
        ratios.append(button_ratio(env, case.target))
    actions = []
    for row, parameters in [(contact, changed), *((row, row["kwargs"]) for row in remaining)]:
        item = motion.execute(row["tool"], parameters)
        item["archived_call"] = row["index"]
        item["archived_result"] = {key: row["summary"][key] for key in
                                   ("reached", "holding", "final_xyz") if key in row["summary"]}
        actions.append(item)
    if case.kind == "grasp" and not any(item["tool"] == "grip" for item in actions):
        actions.append(motion.execute("grip", {"arm": original["arm"], "gripper": 1})
                       | {"diagnostic_close": True})
    if case.kind == "grasp" and actions[-1]["tool"] == "grip":
        # Use one shared lift probe when the archived attempt ended without one.
        probe = dict(original, xyz=[*original["xyz"][:2], .91], gripper=1, path="auto")
        actions.append(motion.execute("move_pose", probe) | {"diagnostic_lift": True})

    final = fingerprint(env, motion, case.target)
    if case.kind == "grasp":
        dz = final["target_pose"][0][2] - before["target_pose"][0][2]
        target_to_tcp = float(np.linalg.norm(
            np.subtract(final["target_pose"][0], final["tcp_xyz_m"][original["arm"]])))
        truth = bool(dz >= .05 and target_to_tcp <= .085)
        reported = bool(next(item["result"]["holding"] for item in actions if item["tool"] == "grip"))
        physical = {"target_lift_mm": dz * 1000, "target_tcp_distance_mm": target_to_tcp * 1000,
                    "gripper_reported_holding": reported}
        decision_source = "grip.holding proxy for accepting grasp"
    else:
        truth = ratios[0] > .9 and min(ratios) < .5 and ratios[-1] > .9
        reported = True  # Archived loop records an attempt and advances its index unconditionally.
        physical = {"button_ratio_before": ratios[0], "button_min_ratio": min(ratios),
                    "button_ratio_after": ratios[-1], "button_samples": ratios,
                    "down_receipt_reached": actions[0]["result"].get("reached")}
        decision_source = "archived count advances unconditionally after attempt"
    accepted = truth if mode == "feedback" else reported
    requested_error = 1000 * (np.asarray(changed["xyz"]) - oracle)
    return {
        "mode": mode, "layout": layout, "archive": str(archive.relative_to(ROOT)),
        "policy_cell": str((archive / "workspace" / case.reference).relative_to(ROOT)),
        "physical_boundary": case.kind, "target": case.target, "before": before, "after": final,
        "truth_landmark_xyz_m": oracle.tolist(), "request_error_xyz_mm": requested_error.tolist(),
        "approach": approach, "actions": actions, "physical": physical,
        "local_truth_success": truth, "unmodified_feedback_accepts": reported,
        "downstream_accepts": accepted, "feedback_decision_correct": accepted == truth,
        "decision_source": decision_source, "partial_rollout_score": score(env),
    }


def main():
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=CASES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--audit-press-count", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    case = CASES[args.task]
    if args.audit_press_count and case.kind != "press":
        parser.error("--audit-press-count requires --task press_by_number")
    archive = ROOT / "outputs" / case.archive
    calls = records(archive)
    saved = json.loads((archive / "result.json").read_text())
    add_zero_delay_kit_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    try:
        env = make_environment(app, saved["task"], need_planner=False)
        try:
            if args.audit_press_count:
                audit = press_count_audit(env, case, calls, saved["seed"])
                (args.out / "press-count-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
                print(f"BOTTLENECK press-count-audit {audit['true_count']}/{audit['archived_count']} "
                      f"cycles, reached would count {audit['count_if_reached']}", flush=True)
                return
            for mode in args.modes:
                result = run(env, case, mode, archive, calls, saved["seed"])
                output = args.out / f"{args.task}-{mode}.json"
                output.write_text(json.dumps(result, indent=2) + "\n")
                print(f"BOTTLENECK {output.name} physical={result['local_truth_success']} "
                      f"accepts={result['downstream_accepts']}", flush=True)
        finally:
            env.close()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
