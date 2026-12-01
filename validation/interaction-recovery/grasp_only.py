"""One RGB-guided grasp and short lift on real RoboDojo benchmark layouts."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import time_ns
from typing import NamedTuple

import numpy as np

from run_official import MODES, REPO, prepare, read, run, write
from score_official import records
from pyrualean.hosts import robodojo_kinematics as kin


class Case(NamedTuple):
    task: str
    layout: int
    query: str
    label: str


CASES = (
    Case("general_pickup", 48, "the gray tape dispenser", "target"),
    Case("stack_blocks", 46, "the wooden block", "block_2"),
)
MAX_TURNS = 16
BUDGET_S = 420


def policy():
    """Restrict the evaluation harness while retaining both production controllers."""
    from pyrualean import migrations, play
    from pyrualean.hosts import xpolicylab_robodojo_rgb as host

    dump_card = host.dump_card
    configure = migrations.configure_migration

    def grasp_card(toolkit, cell, out_dir):
        original = dump_card(toolkit, cell, out_dir)
        case = next(case for case in CASES if (case.task, case.layout) == (cell.task, cell.seed))
        instruction = (
            f"Find {case.query} from current RGB and attempt one grasp on it. "
            "Choose the arm and a feasible grasp pose from the images and calibration. "
            "Use locate or locate_candidate before the grasp. Use one explicit set_gripper(CLOSE) "
            "at the contact pose, then lift approximately 6 cm without changing XY or orientation. "
            "Stop after observing whether the intended object moved with the gripper. Leave it where "
            "the short lift ended. This experiment ends at the grasp and short lift."
        )
        card = replace(original, task_language=instruction)
        write(out_dir / "card.json", asdict(card))
        return card

    def configure_grasp(kit, config, **options):
        result = configure(kit, config, **options)
        robo = kit.robo
        action = robo._stateful
        closure = None
        lifted = False

        def limit(tool, params, build):
            nonlocal closure, lifted
            arm, grip = params.get("arm"), params.get("gripper", robo.KEEP)
            if closure is None and tool == "move_pose" and grip == robo.CLOSE:
                raise ValueError("Use set_gripper(CLOSE) at the contact pose for this one-grasp probe.")
            if closure is not None:
                grasp_arm, start = closure
                if tool != "move_pose" or grip == robo.OPEN:
                    raise ValueError("The grasp probe permits one close and no release.")
                if arm == grasp_arm:
                    displacement = np.subtract(params["xyz"], start)
                    if lifted or np.linalg.norm(displacement[:2]) > .018 or not .034 <= displacement[2] <= .083:
                        raise ValueError("Only one short vertical lift is in scope. Inspect the current RGB.")
            receipt = action(tool, params, build)
            if tool == "grip" and grip == robo.CLOSE and receipt.steps_used > 0:
                closure = (arm, robo.state().arm(arm).tcp_pos)
            if closure is not None and tool == "move_pose" and arm == closure[0]:
                lifted |= receipt.steps_used > 0
            return receipt

        robo._stateful = limit
        harness = kit.general_harness
        precision = getattr(harness, "precision_execution", None)
        if precision is not None:
            review_finish = harness.execute_finish

            def finish_grasp(args, finish):
                # A decisive bound lift completes the probe for all three outcomes.
                if lifted and precision.reports:
                    report = precision.reports[-1]
                    bound = report.get("visual_evidence", {}).get("bound_short_lift", {})
                    status = bound.get("status")
                    if report["operation"] == "grasp" and status in {
                        "confirmed", "empty", "wrong_object",
                    }:
                        return finish(args)
                return review_finish(args, finish)

            harness.execute_finish = finish_grasp
        return result

    host.dump_card = grasp_card
    migrations.configure_migration = configure_grasp
    return play.main()


def score(folder, case):
    calls = records(folder / "calls.jsonl")
    frames = {frame["step"]: frame for frame in records(folder / "bench/native-feedback-truth.jsonl")}
    phase = records(folder / "observation_phases/events.jsonl")
    used, close, lift, estimates, surface_points = 0, None, None, [], []
    for row in calls:
        start, used = used, used + (row.get("env_steps") or 0)
        tool, args, summary = row["tool"], row["kwargs"], row["summary"]
        if close is None and tool in ("locate", "locate_mask") and summary.get("center_xyz") and used in frames:
            center = np.asarray(summary["center_xyz"])
            distances = {label: float(np.linalg.norm(np.asarray(xyz) - center))
                         for label, xyz in frames[used]["positions"].items()}
            ranked = sorted(distances, key=distances.get)
            nearest = ranked[0]
            supported = distances[nearest] < .10 and (len(ranked) == 1 or
                        distances[ranked[1]] - distances[nearest] >= .018)
            offset = center - frames[used]["positions"][case.label]
            estimates.append({"call": row["index"], "native_step": used, "camera": args.get("camera"),
                              "nearest": nearest if supported else None, "center_xyz_m": center.tolist(),
                              "identity": ("target" if nearest == case.label else "other") if supported else "unknown",
                              "target_center_error_mm": round(1000 * distances[case.label], 2),
                              "target_center_xy_error_mm": round(1000 * np.linalg.norm(offset[:2]), 2),
                              "target_center_z_error_mm": round(1000 * float(offset[2]), 2)})
        if close is None and tool == "back_project" and summary.get("world_xyz") and used in frames:
            point = np.asarray(summary["world_xyz"])
            offset = point - frames[used]["positions"][case.label]
            surface_points.append({"call": row["index"], "native_step": used, "camera": args.get("camera"),
                                   "world_xyz_m": point.tolist(),
                                   "target_center_xy_offset_mm": round(1000 * np.linalg.norm(offset[:2]), 2)})
        if tool == "grip" and args.get("gripper") == 1 and used > start and close is None:
            close = (args["arm"], start, used, summary)
        if close and tool == "move_pose" and args.get("arm") == close[0] and used > start:
            lift = used
            break
    policy_result = read(folder / "result.json")
    result = {"localizations": estimates, "preclose_back_projections": surface_points,
              "closed": close is not None, "short_lift_executed": lift is not None,
              "native_steps": policy_result.get("env_steps_total"), "policy_wall_s": policy_result.get("policy_wall_s"),
              "policy_status": policy_result["status"],
              "precision_events": dict(Counter(e["type"] for e in phase)),
              "contact_outcomes": [e for e in phase if e["type"] == "contact_outcome"],
              "rgb_receipts": [e for e in phase if e["type"] == "interaction_perception"]}
    if close is None or lift is None:
        return {**result, "grasp_success": False}
    arm, before, _, summary = close
    first, last = frames[before], frames[lift]
    f0, f1 = (kin.fk(arm, frame["joints"][arm]) for frame in (first, last))
    p0, p1 = (kin.tcp(flange) for flange in (f0, f1))
    rotation = f1[:3, :3] @ f0[:3, :3].T
    carried, motion = [], {}
    for label, xyz in first["positions"].items():
        start, end = np.asarray(xyz), np.asarray(last["positions"][label])
        rise = float(end[2] - start[2])
        drift = float(np.linalg.norm(end - (p1 + rotation @ (start - p0))))
        motion[label] = {"rise_mm": round(1000 * rise, 2), "distance_mm": round(1000 * np.linalg.norm(end - start), 2),
                         "rigid_drift_mm": round(1000 * drift, 2)}
        if p1[2] - p0[2] >= .030 and rise >= .025 and drift <= .025 and np.linalg.norm(start - p0) <= .11:
            carried.append(label)
    return {**result, "grasp_success": carried == [case.label], "carried": carried, "motion": motion,
            "gripper_holding": summary.get("holding"), "lift_mm": round(1000 * (p1[2] - p0[2]), 2),
            "preclose_tcp_xyz_m": p0.tolist(),
            "preclose_step": before, "postlift_step": lift, "arm": arm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--task", choices=[case.task for case in CASES])
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = REPO / "outputs/contact-localization-ab/config-on.json"
    baseline = read(source)
    configs = {"baseline": baseline, "interaction": {**baseline, "interaction_recovery": True}}
    for mode, config in configs.items():
        write(root / f"config-{mode}.json", config)
    cases = tuple(case for case in CASES if args.task is None or case.task == args.task)
    modes = (args.mode,) if args.mode else MODES
    expected = len(cases) * len(modes)
    write(root / "protocol.json", {"cases": [case._asdict() for case in cases], "modes": modes,
                                   "max_turns": MAX_TURNS, "budget_s": BUDGET_S, "baseline_source": str(source),
                                   "scope": "One explicit close and short lift; official task reward is not scored."})
    rows = []
    for i, case in enumerate(cases):
        for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
            folder = root / f"{case.task}-{case.layout}" / mode
            if not args.score_only:
                for _ in range(2):
                    if complete(folder):
                        break
                    if folder.exists():
                        archive = root / "infrastructure"
                        archive.mkdir(exist_ok=True)
                        folder.rename(archive / f"{case.task}-{case.layout}-{mode}-{time_ns()}")
                    print(f"Starting single grasp {case.task}-{case.layout} {mode}", flush=True)
                    run(case.task, case.layout, mode, root=root, prepare=prepare,
                        entry=[str(Path(__file__).resolve()), "--policy"], max_turns=MAX_TURNS, budget_s=BUDGET_S)
            if complete(folder):
                rows.append({**case._asdict(), "mode": mode, **score(folder, case)})
            write(root / "summary.json", {"expected": expected, "episodes": rows})
    print(f"Captured {len(rows)}/{expected} grasp probes", flush=True)
    return int(len(rows) != expected)


def complete(folder):
    status = folder / "result.json"
    return ((folder / "calls.jsonl").is_file() and status.is_file()
            and read(status)["status"] in ("completed", "timeout", "call_budget"))


if __name__ == "__main__":
    import sys
    if "--policy" in sys.argv:
        sys.argv.remove("--policy")
        raise SystemExit(policy())
    raise SystemExit(main())
