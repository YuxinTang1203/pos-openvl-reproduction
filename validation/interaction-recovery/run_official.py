"""Matched official RGB-only evaluation of the task-independent interaction layer."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "validation" / name) for name in ("pretrained-transfer", "failure-replay")]
from record_feedback_truth import prepare
from run_contact_pair import run

CASES = (("general_pickup", 23), ("stack_blocks", 23), ("insert_tubes", 39))
MODES = ("baseline", "interaction")
EXTENDED_CASES = (
    ("general_pickup", 23), ("stack_blocks", 23), ("insert_tubes", 39),
    ("general_pickup", 41), ("stack_blocks", 41), ("insert_tubes", 53),
    ("general_pickup", 50), ("stack_blocks", 53), ("insert_tubes", 54),
)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def results(folder, layout):
    official = list((folder / "bench/eval_result").rglob("_result.json"))
    path = folder / "result.json"
    if len(official) != 1 or not path.is_file():
        return None
    detail = next((r for r in read(official[0]).get("details", {}).values()
                   if r["layout_id"] == layout), None)
    result = read(path)
    if detail is None or result["status"] not in ("completed", "timeout", "call_budget"):
        return None
    return official[0], detail, result


def setup(root, cases, modes, baseline_config=None):
    from pyrualean.ablation_v17 import validate_options

    frozen = root / "config-baseline.json"
    if baseline_config is None and not frozen.is_file():
        raise ValueError("A new experiment requires --baseline-config with the reference policy's configuration")
    config = read(baseline_config if baseline_config is not None else frozen)
    if config.get("interaction_recovery"):
        raise ValueError("The reference policy already enables interaction recovery")
    revised = {**config, "interaction_recovery": True}
    validate_options(config)
    validate_options(revised)
    root.mkdir(parents=True, exist_ok=True)
    files = {"config-baseline.json": config, "config-interaction.json": revised,
             "protocol.json": {"cases": list(map(list, cases)), "variants": list(modes),
                               "max_turns": 36, "budget_s": 900, "model_call_timeout_s": 180,
                               "model_max_tokens": 4096, "eval_seed": 0,
                               "official_action_budget": "task default", "model": os.environ["PYRUALEAN_MODEL"],
                               "truth": "Evaluator only. Never passed to either controller.",
                               "metric": "Official full task success and selected-instance lift feedback."}}
    for name, content in files.items():
        path = root / name
        if path.exists() and read(path) != content:
            raise ValueError(f"Cannot change existing experiment {path}")
        write(path, content)


def summarize(root, cases=CASES, modes=MODES):
    from score_official import score
    rows = []
    for task, layout in cases:
        for mode in modes:
            folder = root / f"{task}-{layout}" / mode
            found = results(folder, layout)
            if found is None:
                continue
            path, detail, result = found
            rows.append(dict(task=task, layout=layout, mode=mode, official_success=detail["success"],
                             official_score=detail.get("score"), status=result["status"],
                             native_steps=result.get("env_steps_total"), policy_wall_s=result.get("policy_wall_s"),
                             total_wall_s=result.get("total_wall_s"),
                             official_result=str(path.relative_to(root)), **score(folder)))
    available = {(r["task"], r["layout"], r["mode"]): r for r in rows}
    complete = [(task, layout) for task, layout in cases
                if all((task, layout, mode) in available for mode in modes)]
    matched = list(dict.fromkeys(task for task, _ in complete
                                 if all(tuple(case) in complete for case in cases if case[0] == task)))
    paired = []
    if set(modes) == set(MODES):
        for task, layout in complete:
            baseline, revised = (available[task, layout, mode] for mode in MODES)
            paired.append({
                "task": task, "layout": layout,
                "baseline_success": baseline["official_success"],
                "interaction_success": revised["official_success"],
                "score_delta": round(revised["official_score"] - baseline["official_score"], 4),
                "native_steps_delta": revised["native_steps"] - baseline["native_steps"],
                "total_wall_s_delta": round(revised["total_wall_s"] - baseline["total_wall_s"], 2),
            })
    views = [view for episode in rows for view in episode["active_view_checks"]]
    write(root / "summary.json", {"expected": len(cases) * len(modes), "complete_tasks": matched,
                                  "complete_cases": complete,
                                  "pairs": paired, "active_view_totals": dict(Counter(
                                      view["assessment"] for view in views)),
                                  "episodes": rows})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--baseline-config", type=Path,
                        help="Reference policy JSON for a new experiment; resumed runs use the frozen copy")
    parser.add_argument("--task", choices=[task for task, _ in CASES])
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--case", nargs=2, action="append", metavar=("TASK", "LAYOUT"),
                        help="Select exact official task and layout pairs")
    args = parser.parse_args()
    root = args.out.resolve()
    cases = tuple(case for case in (EXTENDED_CASES if args.extended else CASES)
                  if args.task is None or args.task == case[0])
    if args.case:
        if args.extended or args.task:
            parser.error("--case selects layouts independently of --extended and --task")
        try:
            cases = tuple((task, int(layout)) for task, layout in args.case)
        except ValueError:
            parser.error("--case requires an integer layout")
        if len(cases) != len(set(cases)) or any(task not in {t for t, _ in CASES} or layout < 0
                                                for task, layout in cases):
            parser.error("--case requires distinct supported tasks and nonnegative layouts")
    modes = (args.mode,) if args.mode else MODES
    if args.score_only:
        protocol = read(root / "protocol.json")
        cases, modes = protocol["cases"], protocol["variants"]
    else:
        setup(root, cases, modes, args.baseline_config)
        for index, (task, layout) in enumerate(cases):
            order = modes[index % len(modes):] + modes[:index % len(modes)]
            for mode in order:
                dest = root / f"{task}-{layout}" / mode
                for _ in range(2):
                    if results(dest, layout):
                        break
                    if dest.exists():
                        archive = root / "infrastructure"
                        archive.mkdir(exist_ok=True)
                        dest.rename(archive / f"{task}-{layout}-{mode}-{time.time_ns()}")
                    print(f"Starting {task} layout {layout} {mode}", flush=True)
                    run(task, layout, mode, root=root, prepare=prepare)
                    summarize(root, cases, modes)
    rows = summarize(root, cases, modes)
    expected = len(cases) * len(modes)
    print(f"Finished {len(rows)}/{expected} official episodes")
    return int(len(rows) != expected)


if __name__ == "__main__":
    raise SystemExit(main())
