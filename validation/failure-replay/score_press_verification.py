"""Post-run scoring only. Join controller receipts to physical cycles on the native clock."""
import json
from pathlib import Path
import sys

import numpy as np

from score_heldout_feedback import read, arm_point
from pyrualean.hosts.robodojo_kinematics import rot_from_quat
from run_press_verification import REPO, ROOT
sys.path.insert(0, str(REPO / "validation/pretrained-transfer"))
from score_contact_localization import cap_rest


def score(folder):
    result = json.loads((folder / "result.json").read_text())
    official, = (folder/"bench/eval_result").rglob("_result.json")
    detail, = json.loads(official.read_text())["details"].values()
    layout = result["seed"]
    assert detail["layout_id"] == layout

    path = REPO.parent / f"RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0/press_by_number_{layout}.json"
    items = json.loads(path.read_text())["Articulation"]["SpringButton"]
    caps = {item["label"]: np.array(item["default_pos"]) +
            rot_from_quat(item["default_ori"]) @ (item["scale"] * cap_rest(item["category_idx"]))
            for item in items}

    def label(xy):
        return min(caps, key=lambda k: np.linalg.norm(caps[k][:2] - xy))

    frames = {r["step"]: r for r in read(folder / "bench/native-feedback-truth.jsonl")}
    assert sorted(frames) == list(range(max(frames)+1))
    ends = [0]
    calls = [r for r in read(folder / "calls.jsonl") if r["stateful"]]
    arms = [None]
    for call in calls:
        n = call["env_steps"] or 0
        ends.append(ends[-1] + n)
        arms.extend([call["kwargs"].get("arm", "both")] * n)
    if ends[-1] + 1 == max(frames):
        ends[-1] += 1
        arms.append(calls[-1]["kwargs"].get("arm","both"))
    assert ends[-1] == max(frames), (ends[-1], max(frames))
    cycles = []
    for key in caps:
        down = None
        armed = frames[0]["ratios"][key] > .9
        for i in range(1,len(frames)):
            ratio = frames[i]["ratios"][key]
            if armed and ratio < .5:
                down, armed = i, False
            if ratio > .9:
                if down is not None:
                    side = arms[down]
                    # Simultaneous home can actuate a cap as well. Identify
                    # the closer TCP for this scoring-only distance.
                    candidates = [side] if side in ("left", "right") else ["left", "right"]
                    distance = min(np.linalg.norm(arm_point(frames[down], a)[:2] - caps[key][:2])
                                   for a in candidates)
                    cycles.append(dict(label=key, down=down, up=i, arm=side,
                                       tcp_at_half_stroke_xy_mm=float(1000 * distance)))
                down, armed = None, True
    used = set()
    counts = []
    landings = []
    checks = []
    event_file = folder / "observation_phases/events.jsonl"
    for event in read(event_file) if event_file.exists() else []:
        if event["type"] == "ordered_stroke":
            xy = np.asarray(event["surface_xyz"])[:2]
            key = label(xy)
            delta = np.asarray(event["final_xyz"])[:2] - caps[key][:2]
            landings.append(dict(label=key, source=event["source_step"], final_tcp_xy_mm=float(np.linalg.norm(delta)*1000)))
            event = dict(event, type="contact_outcome", operation="press", center_xy_m=xy,
                         status="confirmed" if event["confirmed"] else "unknown")
        if event["type"] == "contact_outcome" and event["operation"]=="press" and event["status"]=="confirmed":
            lo, hi = [ends[event[k]] for k in ("source_step", "after_step")]
            key = label(event["center_xy_m"])
            possible = [j for j,c in enumerate(cycles) if c["label"]==key and c["arm"] in (event["arm"],"both")
                        and lo < c["up"] <= hi and c["down"] <= hi]
            match = next((j for j in possible if j not in used), None)
            status = "matched" if match is not None else "duplicate" if possible else "false_positive"
            if match is not None:
                used.add(match)
            counts.append(dict(label=key, lo=lo, hi=hi, status=status, cycle=match))
        if event["type"] == "pixel_height_recheck":
            seed = np.array(event["pixel_part"]["xyz_m"])
            key = label(seed[:2])
            z = caps[key][2]
            checks.append(dict(label=key, accepted=event["accepted"], before_z_mm=float(abs(seed[2]-z)*1000),
                               after_z_mm=abs(event["observation"]["world_xyz"][2]-z)*1000 if event["accepted"] else None))
        if event["type"] in ("precision_execution","pixel_part_motion") and event.get("final_xyz_m") and event.get("operation","press")=="press":
            ref = event.get("pixel_part") or event.get("reference") or {}
            command = np.array(event["commanded_xyz_m"])
            key = label(np.array(ref.get("xyz_m", command))[:2])
            delta = np.array(event["final_xyz_m"])[:2] - caps[key][:2]
            landings.append(dict(label=key, source=event["source_step"], final_tcp_xy_mm=float(np.linalg.norm(delta)*1000)))
    return dict(layout=layout, variant=folder.name, success=detail["success"], cycles=cycles,
                missed=len(cycles)-len(used), duplicate=sum(d["status"]=="duplicate" for d in counts),
                false_positive=sum(d["status"]=="false_positive" for d in counts), confirmations=counts,
                landings=landings, height_checks=checks)


if __name__ == "__main__":
    rows = [score(p.parent) for p in sorted(ROOT.glob("press_by_number-*/*/result.json"))
            if list((p.parent/"bench/eval_result").rglob("_result.json"))]
    (ROOT/"scores.json").write_text(json.dumps(rows, indent=2))
    aggregate = []
    for variant in ("baseline", "cycle", "height"):
        subset = [r for r in rows if r["layout"] != 46 and r["variant"] == variant]
        if not subset:
            continue
        cycles = [c for r in subset for c in r["cycles"]]
        errors = [l["final_tcp_xy_mm"] for r in subset for l in r["landings"]]
        checks = [c for r in subset for c in r["height_checks"]]
        aggregate.append(dict(variant=variant, layouts=[r["layout"] for r in subset],
                              successes=sum(r["success"] for r in subset),
                              cycles=len(cycles), missed=sum(r["missed"] for r in subset),
                              duplicates=sum(r["duplicate"] for r in subset),
                              false_positive=sum(r["false_positive"] for r in subset),
                              reported_landings=len(errors),
                              median_final_tcp_xy_mm=float(np.median(errors)) if errors else None,
                              median_half_stroke_tcp_xy_mm=float(np.median(
                                  [c["tcp_at_half_stroke_xy_mm"] for c in cycles])) if cycles else None,
                              rechecks=len(checks), accepted=sum(c["accepted"] for c in checks)))
    (ROOT/"heldout-summary.json").write_text(json.dumps(aggregate, indent=2))
    for r in rows:
        errors = [l["final_tcp_xy_mm"] for l in r["landings"]]
        print(r["layout"],r["variant"],r["success"],len(r["cycles"]),r["missed"],r["duplicate"],
              r["false_positive"],len(errors),round(np.median(errors),1) if errors else None,len(r["height_checks"]))
