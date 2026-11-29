"""Verify the matched design and aggregate the frozen held-out online feedback trial."""
from collections import Counter
import json
from pathlib import Path
import sys

from score_heldout_feedback import score


def summarize(root):
    design = json.loads((root / "protocol.json").read_text())
    configs = [json.loads((root / f"config-{v}.json").read_text()) for v in design["variants"]]
    assert [c.pop("legacy_feedback") for c in configs] == [True,False] and configs[0]==configs[1]
    totals = {v:{op:Counter() for op in ("grasp","press")} for v in design["variants"]}
    pairs = []
    for task in design["tasks"]:
        for seed in design["layouts"]:
            pair = {"task":task, "layout":seed}
            for variant in design["variants"]:
                folder = root / f"{task}-{seed}" / variant
                report = score(folder)
                (folder/"feedback-score.json").write_text(json.dumps(report,indent=2)+"\n")
                assert report["task"]==task and report["seed"]==seed
                official, = (folder/"bench/eval_result").rglob("_result.json")
                official_result = json.loads(official.read_text())
                trial, = official_result["details"].values()
                assert trial["layout_id"] == seed and trial["success"] == report["success"]
                assert report["status"] in ("completed","timeout")
                pair[variant] = {k:report[k] for k in ("success","status","reason","counts","native_steps")}
                pair[variant]["official_score_0_100"] = official_result["score"]
                for op, nums in report["counts"].items():
                    totals[variant][op].update(nums)
            pairs.append(pair)
    wins = {v:sum(p[v]["success"] is True for p in pairs) for v in design["variants"]}
    return dict(pairs=pairs,confusion=totals,official_success=wins,episodes_per_variant=len(pairs))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = summarize(root)
    (root/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))
