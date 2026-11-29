"""Score online actions using the nominated object and the simulator telemetry after execution."""

import json
from collections import defaultdict
import numpy as np
from archive import OUT, BASE
from scene_score import landmark_geometry


def target(task, layout):
    if task == "general_pickup":
        return "target"
    if task == "press_by_number":
        return "button0"  # Frozen instruction in both scenes: left button.
    scene = (
        BASE.parents[2]
        / "RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0"
        / f"{task}_{layout}.json"
    )
    return next(
        o["label"]
        for o in json.loads(scene.read_text())["Rigid"]["block"]
        if o["category_idx"] == 18
    )


def cycles(series):
    ready = False
    down = False
    count = 0
    for v in series:
        if v > 0.9:
            if down:
                count += 1
            ready = True
            down = False
        elif ready and v < 0.5:
            down = True
    return count


def evaluate():
    rows = []
    for path in sorted((OUT / "live").glob("*/*/result.json")):
        d = json.loads(path.read_text())
        task, layout = d["task"], d["layout"]
        label = target(task, layout)
        geometries = json.loads((OUT / f"score-{task}.json").read_text())
        geom = geometries.get(str(layout), {}).get(label)
        states = d["scoring_trajectory"]
        if geom is None:
            geom = landmark_geometry(task, layout, states[0]["positions"])[label]
        delta = (
            np.asarray(states[-1]["positions"][label]) - states[0]["positions"][label]
        )
        if geom:
            geom_delta = np.asarray(states[0]["positions"][label]) - geom["root"]
            center = np.asarray(geom["center"]) + geom_delta
        per = d["perception"]
        obs = per.get("inference", per.get("original", {}))
        if d["variant"] == "anchored":
            obs = per.get("original", {})
        if d["variant"] == "table":
            obs = obs.get("table", {})
        xyz = obs.get("center", obs.get("center_xyz"))
        top = obs.get("top", obs.get("top_z"))
        counts = {
            k: cycles([s["ratios"][k] for s in states]) for k in states[0]["ratios"]
        }
        r = dict(
            task=task,
            layout=layout,
            variant=d["variant"],
            target=label,
            goal=bool(d["decision"]),
            action_count=len(d["actions"]),
            target_lift_mm=float(delta[2] * 1000),
            counts=counts,
            success=bool(delta[2] >= 0.05)
            if not counts
            else counts[label] == 1 and sum(counts.values()) == 1,
        )
        if not counts:
            motions = [a for a in d["actions"] if a["tool"] == "move_pose"]
            last = motions[-1] if motions else {}
            final_tcp = last.get("result", {}).get("final_xyz")
            closed_lift = last.get("input", {}).get("gripper") == 1 and bool(final_tcp)
            distance = (
                float(
                    np.linalg.norm(
                        np.asarray(final_tcp) - states[-1]["positions"][label]
                    )
                )
                if final_tcp
                else None
            )
            r["final_tcp_distance_m"] = distance
            r["success"] = bool(r["success"] and closed_lift and distance <= 0.085)
            last_observation = d.get("second_perception", per)
            r["lift_evidence"] = last_observation.get("lift_evidence")
            r["identity_evidence"] = last_observation.get("identity_evidence")
            r["retried"] = d.get("retried", False)
            r["checked_views"] = per.get("checked_views")
            r["source_camera"] = per.get("original", {}).get("camera")
        if xyz is not None and geom:
            r.update(
                center_mm=float(np.linalg.norm(np.asarray(xyz) - center) * 1000),
                top_mm=abs(top - geom["top"] - geom_delta[2]) * 1000,
            )
        if task == "general_pickup":
            r["target_above_10cm"] = bool(delta[2] > 0.1)
        if counts:
            r["max_stroke_fraction"] = 1 - min(s["ratios"][label] for s in states)
        rows.append(r)
    return rows


if __name__ == "__main__":
    rows = evaluate()
    (OUT / "live-score.json").write_text(json.dumps(rows, indent=2) + "\n")
    groups = defaultdict(list)
    for r in rows:
        groups[r["variant"], "press" if r["counts"] else "grasp"].append(r)
    for k, g in sorted(groups.items()):
        print(
            *k,
            sum(r["success"] for r in g),
            len(g),
            "center/top mm",
            *[
                round(float(np.median([r[s] for r in g if s in r])), 1)
                for s in ("center_mm", "top_mm")
            ],
        )
