"""Replay the fixed stereo acceptance rule with native locate as its fallback."""

import argparse
import json
from pathlib import Path

from compare_depth import run_scene, summarize
from pyrualean.hosts.sam3_service import RemoteSam3


def compare(rows):
    methods = ("locate", "stereo_then_locate")
    counts = {"stereo": 0, "locate": 0, "no_return": 0}
    for row in rows:
        # The geometry backend returns a status before the simulator scores it.
        branch = "stereo" if row["stereo"]["status"] == "accepted" else "locate"
        row["stereo_then_locate"] = row[branch]
        row["branch"] = branch
        counts[branch if row[branch]["xyz_m"] is not None else "no_return"] += 1
    common = [r for r in rows if all(r[m]["xyz_m"] is not None for m in methods)]
    return {
        "queries": len(rows),
        "counts": counts,
        "overall": summarize(rows, methods),
        "common": summarize(common, methods),
        "trials": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sam-url", default="http://127.0.0.1:47821")
    args = parser.parse_args()
    rows = []
    for f in sorted(args.run.glob("*/crop-points.json")):
        rows.extend(run_scene(f.parent, RemoteSam3(args.sam_url)))
    assert len(rows) == 24
    result = compare(rows)
    (args.run / "fallback-comparison.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result["overall"], result["counts"])
