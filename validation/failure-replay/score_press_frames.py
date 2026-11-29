"""Summarize and plot commanded waypoints, measured endpoints and moving-cap contacts."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(path, calls):
    data = json.loads(path.read_text())
    frames = data["frames"]
    receipts = {r["call"]: r for r in data["receipts"]}
    rows = []
    for c in calls:
        samples = [r for r in frames if r["call"] == c]
        last = samples[-1]
        first = samples[0]
        prev = next((r for r in frames if r["frame"] == first["frame"] - 1), None)
        force = [
            (r["frame"], i + 1, p["force_n"])
            for r in samples
            for i, p in enumerate(r["physics"])
            if p["force_n"]
        ]
        subframes = [
            (r["frame"], i + 1, p) for r in samples for i, p in enumerate(r["physics"])
        ]
        overlap = next(
            ((n, i, p["overlaps"]) for n, i, p in subframes if p.get("overlaps")), None
        )
        response = next(
            ((n, i) for n, i, p in subframes if p["travel_mm"] > 0.001), None
        )
        after = next((r for r in frames if r["frame"] == last["frame"] + 1), None)
        retreat = [
            r
            for r in frames
            if after and r["call"] == after["call"] and r["call"] not in calls
        ]
        trails = 0
        for r in reversed(samples):
            if r["target_joints"] != last["target_joints"]:
                break
            trails += 1
        receipt = receipts[c]
        rows.append(
            dict(
                call=c,
                frames=[first["frame"], last["frame"]],
                initial_travel_mm=prev["travel_mm"],
                first_filtered_force=force[0] if force else None,
                first_collider_overlap=overlap,
                first_cap_displacement=response,
                first_mesh_at_face=next(
                    (
                        (n, i, p["face_gap_mm"])
                        for n, i, p in subframes
                        if min(p.get("face_gap_mm", {}).values(), default=1) <= 0
                    ),
                    None,
                ),
                already_down=prev["travel_mm"] > 0.95 * prev["range_mm"],
                commanded_tcp=receipt["replay"]["input"]["xyz"],
                first_half=next(
                    (
                        r["frame"]
                        for r in samples
                        if r["travel_mm"] >= 0.5 * r["range_mm"]
                    ),
                    None,
                ),
                peak_travel_mm=max(r["travel_mm"] for r in samples),
                first_released_frame=next(
                    (
                        r["frame"]
                        for r in retreat
                        if r["travel_mm"] <= 0.05 * r["range_mm"]
                    ),
                    None,
                ),
                original_tcp=receipt["original"]["final_xyz"],
                original_error_mm=1000 * receipt["original"]["dist_to_target_m"],
                replay_tcp=last["tcp"],
                settle_repeats=trails - 1,
                stop=receipt["replay"]["result"]["blocked"],
            )
        )
    drift = [
        float(
            1000
            * np.linalg.norm(
                np.subtract(
                    r["original"]["final_xyz"], r["replay"]["result"]["final_xyz"]
                )
            )
        )
        for r in receipts.values()
    ]
    report = dict(
        presses=rows,
        max_endpoint_difference_mm=max(drift),
        step_counts_match=all(
            r["steps"] == r["replay"]["steps"] for r in receipts.values()
        ),
    )
    (path.parent / "press-diagnosis.json").write_text(json.dumps(report, indent=2))
    fig, ax = plt.subplots(3, 1, figsize=(11, 6.3), sharex=True, layout="constrained")
    f = [r for r in frames if r["frame"] >= rows[0]["frames"][0] - 1]
    x = [r["frame"] for r in f]
    for k, name, col in [
        ("planned_tcp", "Commanded waypoint", "#758493"),
        ("tcp", "Replay TCP", "#165c94"),
    ]:
        ax[0].plot(x, [1000 * r[k][2] for r in f], label=name, color=col)
    ax[0].scatter(
        [r["frames"][1] for r in rows],
        [1000 * r["original_tcp"][2] for r in rows],
        marker="x",
        color="#d46120",
        label="Archived TCP at stop",
        zorder=5,
    )
    ax[0].set_ylabel("World Z (mm)")
    ax[0].legend(ncol=3)
    ax[1].plot(x, [r["travel_mm"] for r in f], color="#237557")
    ax[1].axhline(f[0]["range_mm"] / 2, linestyle=":", color="gray")
    ax[1].set_ylabel("Cap travel (mm)")
    ax[2].plot(
        x,
        [1000 * np.linalg.norm(np.subtract(r["tcp"], r["planned_tcp"])) for r in f],
        color="#a55030",
    )
    for row in rows:
        if row["first_cap_displacement"] and not row["already_down"]:
            ax[1].axvline(
                row["first_cap_displacement"][0],
                color="#994522",
                linestyle=":",
                linewidth=1,
            )
    ax[2].set_ylabel("TCP to waypoint\nerror (mm)")
    ax[2].set_xlabel("Native control frame")
    for i, r in enumerate(rows, 1):
        for a in ax:
            a.axvspan(*r["frames"], color="#769ab5", alpha=0.12)
        ax[0].text(r["frames"][0], 0.9, str(i), transform=ax[0].get_xaxis_transform())
    fig.savefig(path.parent / "press-trace.png", dpi=160)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("calls", type=int, nargs="+")
    a = p.parse_args()
    main(a.path, a.calls)
