"""Replay matched RoboDojo grasp branches selected from archived zero-step refusals."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import traceback
from types import SimpleNamespace

import numpy as np
from isaaclab.app import AppLauncher

from replay import Motion, make_environment, pose


CASES = {
    "combined-r15": (17, 20, 100, 1, 8.873),
    "review-r16": (11, 14, 58, 6, 6.341),
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def positions_for(env, labels):
    positions = {label: pose(env, label)[0] for label in labels}
    if any(xyz.shape != (3,) or not np.isfinite(xyz).all() for xyz in positions.values()):
        raise RuntimeError("RoboDojo scene is missing recorded block poses")
    return positions


def preflight(motion, geometry, params, workspace):
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.interaction_loop import InteractionLoop
    from pyrualean.interaction_state import InteractionState
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    loop = InteractionLoop.__new__(InteractionLoop)
    toolkit = NativeToolkit(motion.bridge, None, workspace, colour_only=True)
    loop.robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
    loop.observer = SimpleNamespace(primitives=motion.primitives)
    loop.grasp_approach_arms = ("left", "right")
    events = []
    loop.recovery = SimpleNamespace(phases=SimpleNamespace(
        event=lambda name, **kwargs: events.append({"name": name, **kwargs})))
    target = SimpleNamespace(center=geometry["center_xyz"], top_z=geometry["top_z"])
    step = motion.bridge.get_status()["step"]
    loop.current = InteractionState("archived_target", "lift the selected block", {},
                                    {"source_step": step}, target)
    start = perf_counter()
    decision = loop.select_grasp_arm(params["xyz"], preferred=params["arm"],
                                     pitch=params["pitch"], yaw=params["yaw"],
                                     roll=params.get("roll", 0.), path=params["path"])
    return decision, events, perf_counter() - start, motion.bridge.get_status()["step"] - step


def replay_case(env, archive, case, mode, workspace):
    failure, takeover, carry, measurement, historical_wait = CASES[case]
    episode = archive / case / "pairs/wood-s1/wood-s1/prior"
    calls = {row["index"]: row for row in read_jsonl(episode / "calls.jsonl")}
    truth = read_jsonl(episode / "bench/native-feedback-truth.jsonl")
    record = json.loads((episode / "scored.json").read_text())
    assert record["task"] == "stack_blocks" and record["eval_seed"] == 1 and record["layout"] == 46
    env.reset(seed=[record["layout"]])
    env.run_reward()
    motion = Motion(env)
    positions = positions_for(env, truth[0]["positions"])
    mismatch = max(np.linalg.norm(xyz - truth[0]["positions"][label])
                   for label, xyz in positions.items())
    if mismatch > .002:
        raise RuntimeError(f"{case}: reset layout differs from the archive by {mismatch:.3f} m")

    original = {**calls[failure]["kwargs"], "roll": 0.}
    chosen = dict(original)
    request_count = 0
    decision = None
    events = []
    decision_s = 0.
    if mode == "preflight":
        # The recorded binding predates the opening of the nonselected right arm.
        decision, events, decision_s, spent = preflight(
            motion, calls[measurement]["summary"], original, workspace)
        if spent or decision["arm"] is None:
            raise RuntimeError(f"{case}: expected a read-only arm selection, received {decision}")
        chosen["arm"] = decision["arm"]

    actions = []
    for index, call in calls.items():
        if index < failure and call["stateful"]:
            actions.append(motion.execute(call["tool"], call["kwargs"]))
    steps_before = int(motion.bridge.get_status()["step"])
    if mode == "baseline":
        start = perf_counter()
        rejected = motion.execute("move_pose", original)
        decision_s = perf_counter() - start
        actions.append(rejected)
        if rejected["steps"] or not rejected["result"].get("ik_error"):
            raise RuntimeError(f"{case}: expected a zero-step IK refusal, received {rejected}")
        # Replay the archived planner response at this handoff boundary.
        request_count += 1
        chosen["arm"] = calls[takeover]["kwargs"]["arm"]

    actions.append(motion.execute("move_pose", chosen))
    for index, call in calls.items():
        if takeover < index <= carry and call["stateful"]:
            actions.append(motion.execute(call["tool"], {**call["kwargs"], "arm": chosen["arm"]}))
    close = next(action for action in reversed(actions) if action["tool"] == "grip")
    result_positions = positions_for(env, positions)
    target = "block_1"
    lift = result_positions[target][2] - positions[target][2]
    others = max(np.linalg.norm(result_positions[label] - positions[label])
                 for label in positions if label != target)
    distance_to_hand = np.linalg.norm(result_positions[target] - motion.tcp(chosen["arm"]))
    return {
        "episode": case, "mode": mode, "eval_seed": 1, "layout": record["layout"],
        "target": target, "reset_max_delta_m": float(mismatch), "archive_failure_call": failure,
        "branch_native_step": steps_before, "chosen_arm": chosen["arm"],
        "handoffs_replayed": request_count, "historical_handoff_wait_s": historical_wait,
        "local_decision_wall_s": decision_s, "preflight": decision, "events": events,
        "actions": actions, "target_lift_m": float(lift), "other_block_motion_m": float(others),
        "target_distance_to_hand_m": float(distance_to_hand),
        "grasp_success_through_lift": bool(close["result"].get("holding") and lift >= .05
                                           and distance_to_hand <= .04 and others <= .005),
        "native_steps": int(motion.bridge.get_status()["step"]),
    }


def main():
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    add_zero_delay_kit_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    env = None
    try:
        env = make_environment(app, "stack_blocks", need_planner=False, eval_seed=1)
        results = []
        for case in CASES:
            for mode in ("baseline", "preflight"):
                result = replay_case(env, args.archive, case, mode, args.out / f"{case}-{mode}")
                (args.out / f"{case}-{mode}.json").write_text(json.dumps(result, indent=2))
                results.append(result)
        (args.out / "results.json").write_text(json.dumps(results, indent=2))
    except Exception:
        (args.out / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
