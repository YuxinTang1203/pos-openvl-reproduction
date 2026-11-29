#!/usr/bin/env python3
"""Replay one confirmed first-descent slip and the two false stops using saved RGB."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pyrualean.robodojo_insert_alignment import CAP_MIDPOINT_M
from pyrualean.robodojo_insert_slip import check_cap_slip


def replay(directory, variant, *, steps=None):
    source = directory / "results.json"
    row = next(row for row in json.loads(source.read_text()) if row["variant"] == variant)
    layout = row["layout"]
    episode = directory / f"layout-{layout}-{variant}"
    old = (row["recovery"].get("alignment") or {}).get("first_descent")
    if steps is None:
        steps = tuple(old[phase]["observations"][0]["step"] for phase in ("before", "after"))
    calls = []

    def image(camera, *, step):
        calls.append((camera, step))
        with Image.open(episode / "steps" / f"{step:04}" / f"{camera}.png") as frame:
            return np.asarray(frame.convert("RGB"))

    result = check_cap_slip(image, holder="right", before_step=steps[0], after_step=steps[1])
    # Simulator ground truth is used only after classification.
    if "first_descent_truth" in row:
        before, after = (row["first_descent_truth"][phase] for phase in ("before", "after"))
    else:
        moves = row["rack_motion_trace"]
        first_holder = next(i for i, move in enumerate(moves) if move["arm"] == "right")
        before, after = moves[first_holder - 1:first_holder + 1]
        assert before["step"] == after["start_step"]
    before_tip, after_tip = (np.asarray(sample["tip_local_m"]) for sample in (before, after))
    cap_shift = (after_tip - before_tip
                 + CAP_MIDPOINT_M * np.subtract(after["axis_local"], before["axis_local"]))
    return {"layout": layout, "source": str(source), "old_stop_reason": row["stop_reason"],
            "old_first_descent_rgb_tip_mm": None if old is None else 1000 * old["tip_drift_m"],
            "truth_first_descent_tip_mm": float(1000 * np.linalg.norm(after_tip - before_tip)),
            "truth_first_descent_cap_mm": float(1000 * np.linalg.norm(cap_shift)),
            "native_steps": [before["step"], after["step"]], "images_read": calls, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Directory containing the prior runs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = args.runs.resolve()
    records = [
        replay(runs / "insert-regrasp-wrist-repeats/confirmed-1-layout-0", "wrist", steps=(45, 46)),
        *(replay(runs / f"insert-regrasp-components/repeat-{repeat}-layout-54/components", "components")
          for repeat in (1, 3)),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2) + "\n")
    for row in records:
        print(f"layout {row['layout']} {row['status']}: "
              f"true cap travel {row['truth_first_descent_cap_mm']:.3f} mm, "
              f"wrist {row['primary'].get('apparent_displacement_mm', float('nan')):.3f} apparent mm, "
              f"confirmation {[item.get('apparent_displacement_mm') for item in row['confirmation']]}")


if __name__ == "__main__":
    main()
