"""Episode scoring and intervention coverage for the RGB-only three-arm ablation."""
import json
from run_rgb3d_ab import CASES, ROOT

MODES = ("baseline","localization","closed")


def row_for(task,seed,mode,folder):
    path = folder/"result.json"
    official = list((folder/"bench/eval_result").rglob("_result.json"))
    if not path.exists() or len(official)!=1:
        return None
    result = json.loads(path.read_text())
    details = json.loads(official[0].read_text())["details"].values()
    details = next((d for d in details if d["layout_id"]==seed),None)
    if details is None or result["status"] not in ("completed","timeout","call_budget"):
        return None
    log = folder/"observation_phases/events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    corrections = [e for e in events if e["type"]=="rgb3d_tracked_approach"]
    return dict(task=task,layout=seed,mode=mode,success=details["success"],score=details.get("score"),
                status=result["status"],
                archive=str(folder.relative_to(ROOT)),
                localized=sum(e["type"] in ("rgb3d_locate_applied","rgb3d_projection_applied") for e in events),
                model_errors=sum(e["type"]=="rgb3d_inference_unavailable" for e in events),
                tracked=len(corrections),corrected=sum(e["applied"] for e in corrections))


def summary():
    rows = []
    for task,seed in CASES:
        for mode in MODES:
            folder = ROOT/f"{task}-{seed}"/mode
            previous = sorted((ROOT/"infrastructure").glob(f"{task}-{seed}-{mode}-*"))
            for candidate in (*previous,folder):
                row = row_for(task,seed,mode,candidate)
                if row is not None:
                    rows.append(row)
                    break
    completed = [task for task,seed in CASES if sum(r["task"]==task for r in rows)==len(MODES)]
    aggregate = {m:{"wins":sum(r["success"] for r in rows if r["mode"]==m and r["task"] in completed),
                    "complete_pairs":len(completed)} for m in MODES}
    report = dict(rows=rows,paired_summary=aggregate,expected=len(CASES)*len(MODES))
    (ROOT/"online-score.json").write_text(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    print(json.dumps(summary(),indent=2))
