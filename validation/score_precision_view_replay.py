"""Summarize reconstructed camera failure categories and truth-scored corrections."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    root = args.runs
    rows = [row for path in sorted(root.glob("*/results.json")) for row in json.loads(path.read_text())]
    uncertain = [row for row in rows if row["archived_status"] == "uncertain"]
    blockers = Counter()
    for item in uncertain:
        labels = set()
        if item["reference"] is None:
            labels.add("no_named_target_association")
        for view in item["passive_views"]:
            reason = view.get("reason", "")
            if reason == "seed_on_robot":
                labels.add("projected_robot_occlusion")
            elif reason == "outside_view":
                labels.add("outside_view")
            elif reason == "not_a_local_region":
                labels.add("mask_not_associated_with_target")
            elif reason == "no_segment":
                labels.add("segmentation_missing_cause_unresolved")
            elif "geometry" in reason or "above the table" in reason:
                labels.add("geometry_not_supported")
        blockers.update(labels)
        item["reconstructed_blockers"] = sorted(labels)
    corrected = [row for row in rows if row["refined_xy_error_mm"] is not None]
    improved = [row for row in corrected if row["refined_xy_error_mm"] < row["reference_xy_error_mm"]]
    summary = {
        "replayed": len(rows), "archived_uncertain": len(uncertain),
        "reconstructed_uncertain": sum(row["passive_status"] == "uncertain" for row in rows),
        "reconstructed_blockers_on_archived_uncertain": dict(blockers),
        "archived_rejected_view_reasons": dict(Counter(view["reason"] for row in uncertain
                                                      for view in row["archived_views"] if "reason" in view)),
        "active_results": dict(Counter(row["active_status"] for row in rows)),
        "active_attempts": dict(Counter(view.get("status", view["kind"]) for row in rows
                                        for view in row["extra_views"])),
        "proposed_corrections": sum(row["proposed_shift_xy_m"] is not None for row in rows),
        "truth_scored_corrections": len(corrected), "improved_truth_scored_corrections": len(improved),
        "improved_and_within_5mm": sum(row["refined_xy_error_mm"] <= 5 for row in improved),
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
