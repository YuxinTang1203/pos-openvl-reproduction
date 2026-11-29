"""Plot moving examples closest to the median 3D RMSE for each operation."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from archive import BASE, OUT, records
from scene_score import STROKE_M

rows = json.loads((OUT / "track-score.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for ax, (kind, cutoff, title) in zip(
    axes, [("grasp", 12, "Object lift"), ("press", 5, "Button travel")]
):
    moving = [
        r
        for r in rows
        if r["kind"] == kind
        and r.get("endpoint")
        and r.get("truth_peak_dz_mm", 0) > cutoff
    ]
    median = np.median([r["rmse_mm"] for r in moving])
    row = min(moving, key=lambda r: abs(r["rmse_mm"] - median))
    tracks = json.loads((OUT / row["run"] / "tracks.json").read_text())
    track = next(
        t for t in tracks if t["after_step"] == row["after_step"] and t["kind"] == kind
    )
    ticks = track["times"]
    label = row["label"]
    states = {
        s["step"]: s
        for s in records(BASE / row["run"] / "bench/native-feedback-truth.jsonl")
    }
    truth = np.asarray(
        [
            states[t]["positions"][label][2]
            + (STROKE_M * states[t]["ratios"][label] if kind == "press" else 0)
            for t in ticks
        ]
    )
    pred = np.asarray(
        [v[2] if v is not None else np.nan for v in track["displacement_m"]]
    )
    x = np.asarray(ticks) - ticks[0]
    ax.axhline(0, color=".8", lw=0.8)
    ax.plot(
        x,
        (truth - truth[0]) * 1000,
        color="#142c4a",
        lw=2.5,
        label="Simulator ground truth",
    )
    ax.plot(
        x, (pred - pred[0]) * 1000, "o-", ms=3, color="#d64a21", lw=1.4, label="MV-TAP"
    )
    ax.set(
        title=title,
        xlabel="Simulator steps since reference frame",
        ylabel="Vertical displacement (mm)",
    )
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(
        0.03,
        0.96,
        row["run"].replace("/", " · "),
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )
    ax.margins(y=0.2)
axes[1].legend(loc="lower right", fontsize=8, frameon=False)
fig.savefig(OUT / "tracked-motion.png", dpi=170)
