"""Run the integrated controller on the three frozen official hang_mugs layouts."""
import argparse
import os
from pathlib import Path
import time

from run_official_ab import LAYOUTS, REPO, read, row_for, run, write_json

BASELINE = REPO / "outputs/hang-mugs-staging-ab"
MODE = "integrated"


def metrics(root, row):
    folder = root / f"hang_mugs-{row['layout']}" / row["mode"]
    result = read(folder / "result.json")
    generation = result.get("generation", {})
    from json import loads
    log = folder / "observation_phases/events.jsonl"
    events = [loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    branches = [event for event in events if event["type"] == "mug_execution"]
    log = folder / "openai_events.jsonl"
    runtime = [loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    calls = [event for event in runtime if event.get("type") == "request"]
    model_seconds = sum(event.get("latency_s", 0.) or 0. for event in calls)
    return {**row, "native_steps": result.get("env_steps_total"),
            "policy_wall_s": result.get("policy_wall_s"),
            "model_requests": generation.get("requests"), "model_wait_s": round(model_seconds, 2),
            "python_cells": generation.get("python_cells"),
            "automatic_branches": branches,
            "branch_native_steps": sum(row["native_steps"] for row in branches)}


def summarize(root, layouts):
    rows = [metrics(root, row) for seed in layouts if (row := row_for(root, seed, MODE))]
    previous = [metrics(BASELINE, row) for row in read(BASELINE / "summary.json")["episodes"]]
    data = {"layouts": list(layouts), "expected": len(layouts), "integrated": rows,
            "previous_controls": previous,
            "successes": sum(row["official_success"] for row in rows)}
    write_json(root / "summary.json", data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--layouts", nargs="+", type=int, choices=LAYOUTS, default=LAYOUTS)
    parser.add_argument("--match-motion-target", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    protocol = read(BASELINE / "protocol.json")
    if os.environ["PYRUALEAN_MODEL"] != protocol["model"]:
        raise RuntimeError("Model differs from the previous matched evaluation")
    config = read(BASELINE / "config-active-view-restage.json")
    config["mug_execution"] = True
    if args.match_motion_target:
        config["mug_match_motion_target"] = True
    layouts = tuple(dict.fromkeys(args.layouts))
    for name, data in ((f"config-{MODE}.json", config), ("protocol.json", {
            **protocol, "layouts": list(layouts), "variants": [MODE], "previous_controls": str(BASELINE)})):
        dest = root / name
        if dest.exists() and read(dest) != data:
            raise ValueError(f"Cannot change an existing trial: {dest}")
        write_json(dest, data)
    for seed in layouts:
        dest = root / f"hang_mugs-{seed}" / MODE
        for _ in range(2):
            if row_for(root, seed, MODE):
                break
            if dest.exists():
                failed = root / "infrastructure"
                failed.mkdir(exist_ok=True)
                dest.rename(failed / f"hang_mugs-{seed}-{time.time_ns()}")
            print(f"Starting hang_mugs layout {seed} integrated", flush=True)
            run("hang_mugs", seed, MODE, root=root)
            summarize(root, layouts)
    summary = summarize(root, layouts)
    print(f"Finished {len(summary['integrated'])}/{len(layouts)} layouts, {summary['successes']} successful")
    return int(len(summary["integrated"]) != len(layouts))


if __name__ == "__main__":
    raise SystemExit(main())
