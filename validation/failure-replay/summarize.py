"""Check paired branch comparability and summarize recorded replay outcomes."""

import argparse
import json
from math import dist
from pathlib import Path


def paired_distance(before, after):
    if isinstance(before, dict):
        return max((paired_distance(before[key], after[key]) for key in before), default=0.)
    if isinstance(before, list):
        return dist(before, after)
    return 0.


def historical(after, before):
    common = list(zip(*[
        [action for action in row["actions"] if action["source_index"] < 75]
        for row in (before, after)
    ], strict=True))
    assert all(a["source_index"] == b["source_index"] and a["input"] == b["input"]
               for a, b in common)
    tcp = [dist(a["result"]["final_xyz"], b["result"]["final_xyz"])
           for a, b in common if a["result"].get("final_xyz") and b["result"].get("final_xyz")]
    baseline, oracle = before["pre_release"], after["pre_release"]
    keys = ("tcp_xyz_m", "tip_xyz_m", "hole_xyz_m")
    return {
        "common_action_count": len(common),
        "common_actions_with_native_step_mismatch": sum(a["steps"] != b["steps"] for a, b in common),
        "max_reported_tcp_difference_in_prefix_m": max(tcp, default=None),
        "same_selected_tube": baseline["tube"] == oracle["tube"],
        "pre_release_state_disagreement_m": {key: dist(baseline[key], oracle[key]) for key in keys},
        "baseline_next_action": next(item["tool"] for item in before["actions"] if item["source_index"] == 75),
        "oracle_next_action": after.get("oracle_action"),
        "oracle_descent": after.get("oracle_descent"),
        "baseline_tube_checks_after_retreat": before.get("first_tube_checks_after_retreat"),
        "oracle_tube_checks_after_retreat": after.get("first_tube_checks_after_retreat"),
    }


def summarize(directory):
    data = [json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))
            if "-recorded_actions" in path.stem or "-oracle_xy" in path.stem
            or "-incorrect_observation" in path.stem or "-corrected_observation" in path.stem]
    output = {"runs": [], "pair_checks": {}}
    for run in data:
        fields = ("task", "episode", "layout", "mode", "historical_score", "outcome", "decision", "boundary",
                  "target_lift_m", "selected_instance_lift_m", "reported_holding", "stopped",
                  "pre_release", "after_correction", "before_modified_release", "final_tube_checks")
        row = {key: run[key] for key in fields if key in run}
        if "episode" in run:
            row["recorded_steps"] = sum(item["historical_steps"] or 0 for item in run["actions"])
            row["actions_with_native_step_mismatch"] = sum(
                item["steps"] != item["historical_steps"] for item in run["actions"])
        output["runs"].append(row)
    baseline = next((row for row in data if row.get("episode") == "09-A-l54-r1"
                     and row["mode"] == "recorded_actions"), None)
    if baseline and baseline.get("pre_release"):
        output["pair_checks"]["insert_tubes"] = {
            row["mode"]: historical(row, baseline) for row in data
            if row["mode"] in ("oracle_xy", "oracle_xyz") and row.get("pre_release")
        }
    for task in ("general_pickup", "stack_blocks"):
        rows = {row["mode"]: row for row in data if row["task"] == task}
        for suffix in ("", "_lift_retry"):
            before = rows.get(f"incorrect_observation{suffix}", {})
            after = rows.get(f"corrected_observation{suffix}", {})
            if "boundary" in before and "boundary" in after:
                output["pair_checks"][f"{task}{suffix}"] = {
                    "max_observed_boundary_position_difference_m": paired_distance(
                        before["boundary"], after["boundary"]),
                }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = summarize(args.directory)
    (args.directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
