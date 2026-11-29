"""Report each complete paired episode; parent solver has no access to this code or truth."""
import json
import statistics
from run_ordered_contacts import ROOT
from score_press_verification import score

rows = []
for path in sorted(ROOT.glob("press_by_number-*/*/result.json")):
    if not list((path.parent/"bench/eval_result").rglob("_result.json")):
        continue
    row = score(path.parent)
    events = path.parent/"observation_phases/events.jsonl"
    if events.exists():
        row["program"] = next((event for event in map(json.loads, events.read_text().splitlines())
                               if event["type"]=="ordered_plan"), None)
    row["exit"] = (json.loads(path.read_text()).get("generation") or {}).get("ordered_contacts")
    rows.append(row)
    xy = [c["tcp_at_half_stroke_xy_mm"] for c in row["cycles"]]
    print(row["layout"],row["variant"],row["success"],len(xy),row["missed"],row["false_positive"],
          round(statistics.median(xy),1) if xy else None,row["exit"])
(ROOT/"scores.json").write_text(json.dumps(rows,indent=2))

summary = []
for split, layouts in (("development", {52, 60}), ("fresh", {55, 62})):
    for mode in ("baseline", "ordered", "reachable", "guarded", "adaptive"):
        selected = [r for r in rows if r["layout"] in layouts and r["variant"] == mode]
        if not selected:
            continue
        errors = [c["tcp_at_half_stroke_xy_mm"] for r in selected for c in r["cycles"]]
        summary.append(dict(split=split, variant=mode, layouts=[r["layout"] for r in selected],
                            episodes=len(selected), success=sum(r["success"] for r in selected),
                            cycles=len(errors), missed=sum(r["missed"] for r in selected),
                            false_positive=sum(r["false_positive"] for r in selected),
                            duplicates=sum(r["duplicate"] for r in selected),
                            median_contact_xy_mm=statistics.median(errors) if errors else None))
(ROOT/"paired-summary.json").write_text(json.dumps(summary,indent=2))
