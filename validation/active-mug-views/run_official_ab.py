"""Paired official RGB-only hang_mugs runs. No evaluator state is exposed to the policy."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "validation/pretrained-transfer"))
from run_contact_pair import run

MODES = ("baseline", "active-view", "active-view-restage")
LAYOUTS = (0, 2, 4)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    baseline = read(REPO / "configs/runtime-resolved-outcome-verification.json")
    configs = (baseline, {**baseline, "mug_active_view": True},
               {**baseline, "mug_active_view": True, "mug_restage": True})
    protocol = {"task": "hang_mugs", "layouts": list(LAYOUTS), "variants": list(MODES),
                "control": "existing PoS/OpenVL Fusion with outcome verification",
                "model": os.environ["PYRUALEAN_MODEL"], "max_turns": 36, "budget_s": 900,
                "model_call_timeout_s": 180, "model_max_tokens": 4096,
                "observations": "native RGB-only", "official_action_budget": "task default",
                "primary_metric": "official success across complete matched triplets"}
    files = {"protocol.json": protocol, **{f"config-{m}.json": c for m, c in zip(MODES, configs)}}
    for filename, data in files.items():
        path = root / filename
        if path.exists() and read(path) != data:
            raise ValueError(f"Cannot change an existing experiment: {path}")
        write_json(path, data)


def row_for(root, layout, mode):
    folder = root / f"hang_mugs-{layout}" / mode
    result = folder / "result.json"
    official = list((folder / "bench/eval_result").rglob("_result.json"))
    if not result.is_file() or len(official) != 1:
        return None
    local = read(result)
    records = read(official[0]).get("details", {}).values()
    record = next((r for r in records if r.get("layout_id") == layout), None)
    if record is None or local["status"] not in ("completed", "timeout", "call_budget"):
        return None
    log = folder / "observation_phases/events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
    views = [e for e in events if e["type"] == "inspect_mug"]
    stages = [e for e in events if e["type"] == "stage_mug"]
    return {"layout": layout, "mode": mode, "official_success": bool(record["success"]),
            "official_score": record.get("score"), "status": local["status"],
            "view_calls": [dict(phase=e["phase"], status=e["status"]) for e in views],
            "restage_calls": [e["status"] for e in stages],
            "official_result": str(official[0].relative_to(root))}


def summarize(root):
    rows = [row for layout in LAYOUTS for mode in MODES if (row := row_for(root, layout, mode))]
    matched = [layout for layout in LAYOUTS if sum(r["layout"] == layout for r in rows) == len(MODES)]
    totals = {mode: {"successes": sum(r["official_success"] for r in rows
                                      if r["mode"] == mode and r["layout"] in matched),
                     "episodes": len(matched)} for mode in MODES}
    report = {"complete_layouts": matched, "expected_episodes": len(LAYOUTS) * len(MODES),
              "success_totals": totals, "episodes": rows}
    write_json(root / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    if not args.score_only:
        prepare(root)
        for index, layout in enumerate(LAYOUTS):
            # Rotate condition order by layout while keeping GPU use serial.
            for mode in MODES[index:] + MODES[:index]:
                folder = root / f"hang_mugs-{layout}" / mode
                for _ in range(2):
                    if row_for(root, layout, mode):
                        break
                    if folder.exists():
                        failed = root / "infrastructure"
                        failed.mkdir(exist_ok=True)
                        folder.rename(failed / f"hang_mugs-{layout}-{mode}-{time.time_ns()}")
                    print(f"Starting hang_mugs layout {layout} {mode}", flush=True)
                    run("hang_mugs", layout, mode, root=root)
                    summarize(root)
    report = summarize(root)
    print(json.dumps(report, indent=2))
    return int(len(report["episodes"]) != report["expected_episodes"])


if __name__ == "__main__":
    sys.exit(main())
