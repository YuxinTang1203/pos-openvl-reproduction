"""Compare measured motion with simulated object motion and a zero-motion reference."""

import json
import numpy as np
from archive import BASE, OUT, records
from scene_score import STROKE_M


def evaluate():
    rows = []
    for f in sorted(OUT.glob("*-*/*/tracks.json")):
        folder = BASE / f.parent.parent.name / f.parent.name
        truth = {
            int(r["step"]): r
            for r in records(folder / "bench/native-feedback-truth.jsonl")
        }
        for item in json.loads(f.read_text()):
            row = dict(
                run=str(f.parent.relative_to(OUT)),
                after_step=item["after_step"],
                kind=item["kind"],
            )
            rows.append(row)
            if not item.get("times"):
                continue
            times = item["times"]
            initial = truth[times[0]]
            if (
                not initial["ratios"]
                and item["kind"] == "press"
                or initial["ratios"]
                and item["kind"] == "grasp"
            ):
                continue
            label = min(
                initial["positions"],
                key=lambda name: np.linalg.norm(
                    np.array(initial["positions"][name])[:2] - item["seed"][:2]
                ),
            )
            delta = np.array(
                [
                    np.array(truth[t]["positions"][label]) - initial["positions"][label]
                    for t in times
                ]
            )
            if initial["ratios"]:
                delta[:, 2] += (
                    np.array(
                        [
                            truth[t]["ratios"][label] - initial["ratios"][label]
                            for t in times
                        ]
                    )
                    * STROKE_M
                )
            signal = np.asarray(
                [v if v is not None else [np.nan] * 3 for v in item["displacement_m"]]
            )
            ok = np.isfinite(signal).all(1)
            row.update(
                label=label,
                frames=len(times),
                measured=int(ok.sum()),
                endpoint=bool(ok[-1]),
            )
            if not (ok[0] and ok.any()):
                continue
            signal -= signal[0].copy()
            row.update(
                rmse_mm=float(
                    np.sqrt(((signal[ok] - delta[ok]) ** 2).sum(1).mean()) * 1000
                ),
                stationary_rmse_mm=float(
                    np.sqrt((delta[ok] ** 2).sum(1).mean()) * 1000
                ),
                measured_end_z_mm=float(signal[-1, 2] * 1000) if ok[-1] else None,
                truth_end_z_mm=float(delta[-1, 2] * 1000),
                truth_peak_dz_mm=float(np.ptp(delta[:, 2]) * 1000),
                measured_peak_dz_mm=float(np.ptp(signal[ok, 2]) * 1000),
            )
    return rows


if __name__ == "__main__":
    rows = evaluate()
    (OUT / "track-score.json").write_text(json.dumps(rows, indent=2) + "\n")
    for kind in ("grasp", "press"):
        group = [r for r in rows if r["kind"] == kind]
        cases = [r for r in group if r.get("endpoint") and "rmse_mm" in r]
        moving = [
            r for r in cases if r["truth_peak_dz_mm"] > (12 if kind == "grasp" else 5)
        ]
        for s in [cases, moving]:
            print(
                kind,
                len(group),
                len(s),
                [
                    (k, round(float(np.median([r[k] for r in s])), 2))
                    for k in (
                        "rmse_mm",
                        "stationary_rmse_mm",
                        "measured_peak_dz_mm",
                        "truth_peak_dz_mm",
                    )
                ]
                if s
                else [],
            )
