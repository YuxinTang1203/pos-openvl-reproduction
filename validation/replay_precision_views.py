"""Reconstruct archived close approaches and score active RGB refinement against scene truth."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from isaaclab.app import AppLauncher

from score_precision_execution import CASES, read_events

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "failure-replay"))
from replay import make_environment, pose  # noqa: E402
from compare_insert import Bridge  # noqa: E402


def replay_episode(app, archive, output, task, sam3, selected_steps=None):
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.phase_tools import ObservationPhases
    from pyrualean.precision_execution import PrecisionExecution, assess_refinement
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    saved = json.loads((archive / "result.json").read_text())
    layout = saved["seed"]
    evidence = [row for row in read_events(archive / "observation_phases/events.jsonl")
                if row["type"] == "precision_execution"]
    actions = [row for row in read_events(archive / "calls.jsonl") if row["stateful"]]
    labels = CASES[(task, layout)]
    env = make_environment(app, task, need_planner=False)
    report = output / "results.json"
    summaries = json.loads(report.read_text()) if report.exists() else []
    completed = {row["archived_step"] for row in summaries}
    try:
        for event in evidence:
            step = event["source_step"]
            if step in completed or selected_steps is not None and step not in selected_steps:
                continue
            env.reset(seed=[layout])
            env.is_episode_end = lambda: False
            bridge = Bridge(env)
            destination = output / f"step-{step:03}"
            toolkit = NativeToolkit(bridge, sam3, destination, colour_only=True)
            robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
            for call in actions[:step]:
                toolkit.execute_tool(call["tool"], call["kwargs"])
            assert robo.state().step == step
            original = event["reference"]
            goal = np.asarray(event["requested_xyz_m"])
            start = robo.state().arm(event["arm"]).tcp_pos
            previous = next((call["summary"].get("final_xyz") for call in reversed(actions[:step])
                             if call["tool"] == "move_pose" and call["kwargs"]["arm"] == event["arm"]
                             and call["summary"].get("final_xyz")), None)
            holder_delta = None if previous is None else 1000 * np.linalg.norm(np.subtract(start, previous))
            if original:
                text = original["target"].lower().replace("_", " ")
                candidates = [label for label, names in labels.items() if any(name in text for name in names)]
                label = candidates[0] if len(candidates) == 1 else None
            else:
                label = min(labels, key=lambda label: np.linalg.norm(pose(env, label)[0][:2] - goal[:2]))
            truth_before = pose(env, label)[0] if label else None
            kit = SimpleNamespace(robo=robo, workspace=destination / "workspace")
            phases = ObservationPhases(kit)
            guard = PrecisionExecution(kit, SimpleNamespace(phases=phases), active_view=True)
            try:
                views, status, shift, extra = guard.collect(goal, event["arm"], original)
                passive, _ = assess_refinement(original, views[:2])
                failure = None
            except Exception as exc:
                views, status, shift, extra = [], "replay_error", None, []
                passive, failure = "replay_error", type(exc).__name__
            truth_after = pose(env, label)[0] if label else None
            moved = None if label is None else float(1000 * np.linalg.norm(truth_after[:2] - truth_before[:2]))
            old_error = new_error = None
            if original is not None and truth_before is not None and moved <= 2.:
                old = np.asarray(original["xyz_m"][:2])
                old_error = float(1000 * np.linalg.norm(old - truth_before[:2]))
                if shift is not None:
                    new_error = float(1000 * np.linalg.norm(old + shift - truth_after[:2]))
            summary = {
                "task": task, "layout": layout, "archived_step": step,
                "archived_status": event["perception_status"], "archived_views": event["measurements"],
                "reference": original, "truth_label": label, "truth_xyz_before_m": None if label is None else truth_before.tolist(),
                "truth_xyz_after_m": None if label is None else truth_after.tolist(), "scene_xy_change_mm": moved,
                "reconstructed_holder_delta_mm": holder_delta,
                "passive_status": passive, "passive_views": views[:2], "active_status": status,
                "extra_views": extra, "failure": failure, "proposed_shift_xy_m": None if shift is None else shift.tolist(),
                "reference_xy_error_mm": old_error, "refined_xy_error_mm": new_error,
            }
            summaries.append(summary)
            report.write_text(json.dumps(summaries, indent=2) + "\n")
            print(f"{task} archived step {step}: {passive} -> {status}; XY error {old_error} -> {new_error}", flush=True)
    finally:
        env.close()


def main():
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--steps", nargs="+", type=int)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    add_zero_delay_kit_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    try:
        from pyrualean.hosts.sam3_service import RemoteSam3

        replay_episode(app, args.archive, args.out, args.task,
                       RemoteSam3("http://127.0.0.1:47821", timeout_s=30), args.steps)
    finally:
        app.close()


if __name__ == "__main__":
    main()
