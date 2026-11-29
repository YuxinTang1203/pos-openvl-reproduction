"""Join predictions to simulation truth only after inference and count all eligible attempts."""

from collections import Counter
import json
import numpy as np
from archive import OUT, BASE, records
from compare_lift_models import DEST
from score_live import target


def live_truth():
    labels = {}
    for p in (DEST / "live").glob("*/verified/lift-*.npz"):
        r = json.loads((p.parent / "result.json").read_text())
        object_id = target(r["task"], r["layout"])
        with np.load(p) as packet:
            a, b = (int(packet[k]) for k in ("start_step", "end_step"))
            delta = packet["delta"]
        states = r["scoring_trajectory"]
        travel = (
            np.array(states[b]["positions"][object_id])
            - states[a]["positions"][object_id]
        )
        labels[str(p.relative_to(DEST))] = dict(
            truth=bool(
                delta[2] >= 0.012
                and travel[2] >= 0.65 * delta[2]
                and np.linalg.norm(travel - delta) <= 0.025
            ),
            dz_mm=round(travel[2] * 1000, 1),
        )
    return labels


def score():
    archival = json.loads((OUT / "lift-feedback-score.json").read_text())
    trials = {f"{r['run']}/{r['arm']}-{r['after']}": r for r in archival}
    named = set()
    for path in OUT.glob("*-*/*/tracks.json"):
        run = path.parent.relative_to(OUT)
        events = records(BASE / run / "observation_phases/events.jsonl")
        names = {
            (r["target"], r["step"])
            for r in events
            if r["type"] == "precision_target" and r.get("source") == "locate"
        }
        refs = {
            (r["arm"], r["source_step"]): r.get("reference") or {}
            for r in events
            if r["type"] == "precision_execution"
        }
        for t in json.loads(path.read_text()):
            ref = refs.get((t["arm"], t["source_step"]), {})
            if (ref.get("target"), ref.get("step")) in names:
                named.add(f"{run}/{t['arm']}-{t['after_step']}")
    result = {}
    labels = live_truth()
    for model in ("raft", "molmo"):
        a = json.loads((DEST / f"{model}-archive.json").read_text())
        rows = []
        for key, r in trials.items():
            old = r["previous"] == "confirmed"
            new = old or (
                r["previous"] == "unknown"
                and (model != "molmo" or key in named)
                and a.get(key, {}).get("status") == "confirmed"
            )
            rows.append(dict(key=key, truth=r["truth"], previous=old, updated=new))
        live = json.loads((DEST / f"{model}-live.json").read_text())
        result[model] = dict(
            archived={
                k: dict(
                    Counter(
                        ("T" if r["truth"] == r[k] else "F") + ("P" if r[k] else "N")
                        for r in rows
                    )
                )
                for k in ("previous", "updated")
            },
            live={k: dict(**v, predicted=live[k]["status"]) for k, v in labels.items()},
            rows=rows,
        )
    grasps = []
    for p in sorted((DEST / "live").glob("*/ggcnn/result.json")):
        r = json.loads(p.read_text())
        baseline = json.loads(
            (OUT / "live" / p.parent.parent.name / "baseline/result.json").read_text()
        )
        label = target(r["task"], r["layout"])

        def lift(trial):
            s = trial["scoring_trajectory"]
            return round(
                (s[-1]["positions"][label][2] - s[0]["positions"][label][2]) * 1000, 1
            )

        row = dict(
            scene=p.parent.parent.name, baseline_mm=lift(baseline), ggcnn_mm=lift(r)
        )
        alternative = p.parent.parent / "grconvnet/result.json"
        if alternative.is_file():
            row["grconvnet_mm"] = lift(json.loads(alternative.read_text()))
        fit = p.parent.parent / "grconvnet_fit/result.json"
        if fit.is_file():
            row["grconvnet_fit_mm"] = lift(json.loads(fit.read_text()))
        grasps.append(row)
    result["grasp"] = grasps
    result["in_loop"] = []
    for p in sorted((DEST / "deployed").glob("*/semantic/result.json")):
        trial = json.loads(p.read_text())
        obj = target(trial["task"], trial["layout"])
        for name in ("perception", "second_perception"):
            per = trial.get(name, {})
            if "semantic_steps" not in per:
                continue
            a, b = per["semantic_steps"]
            states = trial["scoring_trajectory"]
            dz = (
                states[b]["positions"][obj][2] - states[a]["positions"][obj][2]
            ) * 1000
            result["in_loop"].append(
                dict(
                    scene=p.parent.parent.name,
                    attempt=name,
                    object_lift_mm=round(dz, 1),
                    model=per["semantic_evidence"],
                )
            )
    result["physical_lifts_over_10cm"] = {
        method: dict(
            success=sum(r[method + "_mm"] > 100 for r in grasps if method + "_mm" in r),
            trials=sum(method + "_mm" in r for r in grasps),
        )
        for method in ("baseline", "ggcnn", "grconvnet", "grconvnet_fit")
    }
    (DEST / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    for label, data in score().items():
        if label in ("grasp", "in_loop", "physical_lifts_over_10cm"):
            print(data)
        else:
            print(
                label,
                data["archived"],
                [(v["dz_mm"], v["predicted"]) for v in data["live"].values()],
            )
