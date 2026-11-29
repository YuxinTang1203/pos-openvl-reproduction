"""Score the first low contact command against initial asset geometry, then official episode success."""
import argparse
import json
from pathlib import Path

import numpy as np

from pyrualean.hosts import robodojo_kinematics as kin
from score_precision_execution import CASES, read_events


def geometry(scene, assets, labels):
    points = {}
    for kind in ("Rigid", "Articulation"):
        for records in scene.get(kind, {}).values():
            for obj in records:
                label = obj.get("label")
                if label not in labels:
                    continue
                meta = assets / "Object/RoboDojo" / kind / obj["category"] / f"{obj['category_idx']:05d}" / "metadata.json"
                vertices = np.array(json.loads(meta.read_text())["geometry"]["oriented_bbox"]["vertices"])
                world = (vertices * obj["scale"]) @ kin.rot_from_quat(obj["default_ori"]).T + obj["default_pos"]
                point = (world.max(axis=0) + world.min(axis=0)) / 2
                if kind == "Articulation":
                    point[2] = world[:,2].max()
                else:
                    point[2] = max(kin.TABLE_Z+.015, point[2])
                points[label] = point
    return points


def episode(folder, assets):
    result = json.loads((folder/"result.json").read_text())
    task, seed = result["task"], result["seed"]
    scene = json.loads((assets/f"Eval_Layout/RoboDojo/arx_x5/0/{task}_{seed}.json").read_text())
    names = CASES[task,seed]
    points = geometry(scene, assets, names)
    events = read_events(folder/"observation_phases/events.jsonl")
    commands = [e for e in events if e["type"] == "precision_execution" and e.get("final_xyz_m")]
    summary = {"task": task, "layout": seed, "variant": folder.name, "status": result["status"],
               "success": result["environment_success"], "contact": None,
               "operations": [e["operation"] for e in commands if e.get("operation")],
               "outcomes": [e for e in events if e["type"] == "contact_outcome"]}
    official = list((folder/"bench/eval_result").glob("**/_result.json"))
    summary["official_score"] = json.loads(official[0].read_text()).get("score") if len(official)==1 else None
    # Use the first low descent only. Later grasps can displace these layout objects.
    for call in read_events(folder/"calls.jsonl"):
        if call["tool"] != "move_pose":
            continue
        xyz = np.array(call["kwargs"]["xyz"])
        if xyz[2] > kin.TABLE_Z+.060:
            continue
        row = next((e for e in commands if e["arm"] == call["kwargs"]["arm"] and
                    np.allclose(e["commanded_xyz_m"], xyz, atol=.00005)), {})
        text = (row.get("reference") or {}).get("target","").lower()
        matching = [k for k, aliases in names.items() if any(alias in text for alias in aliases)]
        label = matching[0] if len(matching)==1 else min(points,key=lambda k: np.linalg.norm(xyz[:2]-points[k][:2]))
        truth = points[label]
        est = row.get("estimated_contact_xyz_m")
        press = task == "press_by_number"
        if est is None and press and row.get("reference"):
            ref = row["reference"]
            est = [*ref["xyz_m"][:2], ref["top_z_m"]]
        if not press:
            est = xyz
        diff = None if est is None else 1000*(np.asarray(est)-truth)
        summary["contact"] = {"source_index":call["index"],"label":label,
                              "association":"reference text" if len(matching)==1 else "nearest layout geometry",
                              "truth_xyz_m":truth.tolist(), "command_xyz_m":xyz.tolist(),
                              "estimated_xyz_m":None if est is None else list(est),
                              "xy_command_error_mm":float(1000*np.linalg.norm(xyz[:2]-truth[:2])),
                              "error_3d_mm":None if diff is None else float(np.linalg.norm(diff)),
                              "height_error_mm":None if diff is None else float(diff[2])}
        break
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--assets", type=Path, default=Path("/home/yuxin/code/RoboDojo/Assets"))
    args = parser.parse_args()
    rows = []
    for p in sorted(args.runs.glob("*/*/result.json")):
        replacement = args.runs/"recovery"/p.relative_to(args.runs)
        final = args.runs/"final"/p.relative_to(args.runs)
        selected = next(path for path in (final, replacement, p) if path.is_file())
        row = episode(selected.parent, args.assets)
        row["result"] = str(selected)
        raw = json.loads(selected.read_text())
        row["model_returncode"] = raw.get("openai_returncode")
        row["native_steps"] = raw.get("env_steps")
        row["previous_results"] = [str(path) for path in (p, replacement) if path != selected and path.is_file()]
        truth = selected.with_name("contact-truth.json")
        if truth.is_file():
            row["replay"] = json.loads(truth.read_text())
        rows.append(row)
    (args.runs/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")
    for r in rows:
        print(r["task"],r["variant"],r["success"],r["contact"])
