"""Summarize matched online cells, independent pickups and archived grasp receipts."""

from collections import Counter
import json
import numpy as np
from archive import OUT
from score_live import evaluate
from score_geometry import score
from score_lift_feedback import evaluate as evaluate_feedback


def summary():
    live = evaluate()
    geom = score()
    receipts = evaluate_feedback()
    paired = [r for r in live if r["layout"] in (23, 41)]
    grouped = {}
    for variant in ("baseline", "map", "contact", "anchored", "table", "withdraw"):
        cells = [r for r in paired if r["variant"] == variant]
        if not cells:
            continue
        groups = {}
        for name, selected in [
            ("grasp", [r for r in cells if not r["counts"]]),
            ("press", [r for r in cells if r["counts"]]),
        ]:
            if selected:
                groups[name] = {
                    "successful": sum(r["success"] for r in selected),
                    "attempted": len(selected),
                    "planned": sum(r["goal"] for r in selected),
                }
        grouped[variant] = groups

    def medians(items, fields):
        return {k: round(float(np.median([r[k] for r in items])), 2) for k in fields}

    return dict(
        online=grouped,
        fresh_pickups=[r for r in live if r["layout"] not in (23, 41)],
        offline_center_top_mm={
            v: medians([r for r in geom if r["variant"] == v], ["center_mm", "top_mm"])
            for v in ("baseline", "map", "table")
        },
        archived_identity_gated={
            g: dict(
                Counter(
                    r["verified"]
                    for r in json.loads((OUT / "identity-score.json").read_text())
                    if r["run"].endswith(g)
                )
            )
            for g in ("old", "new")
        },
        current_online_identity_gated=[r for r in live if r["variant"] == "verified"],
        archived_track_only_feedback={
            g: {
                m: dict(Counter(r[m] for r in receipts if r["run"].endswith(g)))
                for m in ("old", "new")
            }
            for g in ("old", "new")
        },
        online_lift_verification=[
            {
                k: r[k]
                for k in (
                    "task",
                    "layout",
                    "success",
                    "target_lift_mm",
                    "lift_evidence",
                )
            }
            for r in live
            if r["variant"] == "withdraw" and not r["counts"]
        ],
        retries=[
            {k: r[k] for k in ("task", "layout", "success", "target_lift_mm")}
            for r in live
            if r["variant"] == "recover"
        ],
    )


if __name__ == "__main__":
    (OUT / "summary.json").write_text(json.dumps(summary(), indent=2) + "\n")
