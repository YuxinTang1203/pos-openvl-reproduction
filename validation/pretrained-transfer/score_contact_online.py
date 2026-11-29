"""Compare complete official episodes after checking their paired protocol."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs/contact-localization-ab"


def read(path):
    return json.loads(path.read_text())


def main():
    protocol = read(ROOT / "protocol.json")
    on, off = [read(ROOT / f"config-{mode}.json") for mode in ("on", "off")]
    assert on.pop("surface_contact_xy") and on == off
    pairs = []
    for task in protocol["tasks"]:
        for layout in protocol["layouts"]:
            pair = {"task": task, "layout": layout}
            for mode in ("off", "on"):
                folder = ROOT / f"{task}-{layout}" / mode
                run = read(folder / "result.json")
                (official,) = (folder / "bench/eval_result").rglob("_result.json")
                benchmark = read(official)
                (episode,) = benchmark["details"].values()
                assert (
                    run["task"] == task
                    and run["seed"] == episode["layout_id"] == layout
                )
                assert run["status"] in ("completed", "timeout"), (
                    folder,
                    run["status"],
                    run.get("reason"),
                )
                events = folder / "observation_phases/events.jsonl"
                ledger = (
                    [json.loads(line) for line in events.read_text().splitlines()]
                    if events.exists()
                    else []
                )
                attempts = [
                    entry for entry in ledger if entry["type"] == "precision_execution"
                ]
                surfaces = [
                    entry["surface_observation"]
                    for entry in attempts
                    if "surface_observation" in entry
                ]
                pair[mode] = dict(
                    success=episode["success"],
                    score=benchmark["score"],
                    policy_status=run["status"],
                    reason=run["reason"],
                    native_steps=run["env_steps"],
                    precision_approaches=len(attempts),
                    surface_status=dict(Counter(s["status"] for s in surfaces)),
                    corrected=sum(bool(s.get("applied")) for s in surfaces),
                    tool_turns=run["tool_turns"],
                    policy_wall_s=run["policy_wall_s"],
                )
            pairs.append(pair)
    report = dict(
        pairs=pairs,
        successes={v: sum(p[v]["success"] for p in pairs) for v in ("off", "on")},
        gained=sum(p["on"]["success"] and not p["off"]["success"] for p in pairs),
        lost=sum(p["off"]["success"] and not p["on"]["success"] for p in pairs),
    )
    (ROOT / "online-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["successes"], report["gained"], report["lost"])


if __name__ == "__main__":
    main()
