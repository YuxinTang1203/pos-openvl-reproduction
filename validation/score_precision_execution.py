"""Summarize official close-approach A/B episodes from archived public logs."""
import argparse
from collections import Counter
import json
from math import hypot
from pathlib import Path
from statistics import median

import numpy as np

from pyrualean.precision_execution import TCP_TOLERANCE_M, close_approach

CASES = {
    ("general_pickup", 7): {"target": ("power bank", "power_bank", "powerbank")},
    ("stack_blocks", 1): {"block_0": ("wooden", "wood block", "brown"),
                          "block_1": ("purple", "violet"), "block_2": ("black",)},
    ("press_by_number", 1): {"button0": ("left red", "left button"),
                             "button1": ("right red", "middle red"),
                             "button2": ("blue", "confirm button")},
}


def read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def distance_mm(point, truth):
    return 1000 * hypot(point[0] - truth[0], point[1] - truth[1])


def truth_positions(layouts, task, layout, names):
    scene = json.loads((layouts / f"{task}_{layout}.json").read_text())
    return {item["label"]: item["default_pos"]
            for kind in ("Rigid", "Articulation") for items in scene.get(kind, {}).values()
            for item in items if item.get("label") in names}


def score(path, layouts):
    result = json.loads((path / "result.json").read_text())
    official_paths = list((path / "bench/eval_result").glob("**/_result.json"))
    official = json.loads(official_paths[0].read_text()) if len(official_paths) == 1 else {}
    case = (result["task"], result["seed"])
    names = CASES[case]
    truth = truth_positions(layouts, *case, names)
    selections = {r["primitive_ledger_index"]: r["binding_id"]
                  for r in read_events(path / "openvl_visual/events.jsonl")
                  if r["type"] == "selected_mask_geometry"}
    events = read_events(path / "observation_phases/events.jsonl")
    guard = [r for r in events if r["type"] == "precision_execution"]
    checks = [view for row in guard for view in row.get("view_rechecks", [])]
    viewing_moves = {index for v in checks for index in v.get("motion_ledger_indices", [])}
    before_motion, seen, current = True, {}, {}
    moves, descending = [], []
    for call in read_events(path / "calls.jsonl"):
        tool, params, info = call["tool"], call["kwargs"], call["summary"]
        if before_motion and tool in ("locate", "locate_mask") and info.get("center_xyz"):
            query = params.get("text_prompt", selections.get(call["index"], "")).lower()
            labels = [label for label, aliases in names.items() if any(alias in query for alias in aliases)]
            if len(labels) == 1 and labels[0] not in seen:
                label = labels[0]
                point = info["center_xyz"]
                seen[label] = {"query": query, "xyz_m": point, "layout_reference_xyz_m": truth[label],
                               "xy_error_mm": distance_mm(point, truth[label])}
        if tool == "home":
            for arm in ("left", "right") if params.get("arm") == "both" else (params.get("arm"),):
                current.pop(arm, None)
        if tool == "move_pose" and info.get("final_xyz") and "dist_to_target_m" in info:
            arm, goal = params["arm"], np.array(params["xyz"])
            entry = {
                "ledger_index": call["index"], "goal_xyz_m": goal.tolist(), "arm": arm,
                "arrived": bool(info.get("reached") and not info.get("blocked") and not info.get("ik_error")),
                "tcp_error_mm": 1000 * info["dist_to_target_m"],
            }
            if call["index"] not in viewing_moves:
                moves.append(entry)
                if arm in current and close_approach(np.asarray(current[arm]), goal):
                    descending.append(entry)
            current[arm] = info["final_xyz"]
        before_motion = before_motion and not call["env_steps"]
    first = None
    if descending:
        move = descending[0]
        label = min(truth, key=lambda label: distance_mm(move["goal_xyz_m"], truth[label]))
        first = {"nearest_initial_layout_object": label, **move,
                 "xy_distance_to_initial_layout_mm": distance_mm(move["goal_xyz_m"], truth[label])}
    return {
        "task": case[0], "layout": case[1], "variant": path.name, "success": result["environment_success"],
        "status": result["status"], "reason": result["reason"], "native_steps": result["env_steps"],
        "official_score_0_100": official.get("score"),
        "initial_target_xy_by_label": seen, "first_logged_close_approach": first,
        "moves": len(moves), "moves_reached": sum(m["arrived"] for m in moves),
        "close_approaches_executed": len(descending), "close_approaches_reached": sum(m["arrived"] for m in descending),
        "close_approaches_within_5mm": sum(
            m["arrived"] and m["tcp_error_mm"] <= 1000 * TCP_TOLERANCE_M for m in descending
        ),
        "median_close_approach_tcp_error_mm": median(m["tcp_error_mm"] for m in descending) if descending else None,
        "automatic_checks": len(guard), "automatic_perception_statuses": dict(Counter(x["perception_status"] for x in guard)),
        "alternate_views": dict(Counter(v.get("status", v["kind"]) for v in checks)),
        "native_view_steps": sum(v.get("native_view_steps", 0) for v in checks),
        "automatic_motion_statuses": dict(Counter(x["motion_status"] for x in guard)),
        "result": str(path / "result.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--layouts", type=Path, required=True)
    args = parser.parse_args()
    out = args.runs.resolve()
    reports = [score(path.parent, args.layouts) for path in sorted(out.glob("*/*/result.json"))
               if path.parent.name in {"off", "on"}]
    summary = {"trials": reports, "metric_scope": {
        "initial_target_xy": "Official initial layout XY; scored only for unambiguously named static targets before any motion.",
        "first_close_approach": "Distance from planned XY to nearest initial layout reference continues to be a geometric measure only.",
        "arrival": "Native logged close approaches with a known previous same-arm TCP. Dictates neither physical contact nor success.",
        "success": "Official environment verdict, one exploratory episode per task and condition.",
    }}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for row in reports:
        print(row["task"], row["variant"], row["success"], row["initial_target_xy_by_label"],
              row["close_approaches_within_5mm"], row["close_approaches_executed"], row["automatic_perception_statuses"])


if __name__ == "__main__":
    main()
