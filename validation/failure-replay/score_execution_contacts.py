"""Replay archived physical actions for scoring only, sampling targets before each contact."""
import argparse
import json
from pathlib import Path
import sys
import traceback

import numpy as np

from bottleneck import watch_button
from controlled import geometry
from replay import AppLauncher, Motion, make_environment
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_precision_execution import CASES, read_events


def score_contacts(env, folder, task, seed):
    from pyrualean.hosts.robodojo_kinematics import TABLE_Z
    env.reset(seed=[seed])
    env.is_episode_end = lambda: False
    env.run_reward()
    if hasattr(env, "get_score"):
        env.get_score()
    motion = Motion(env)
    labels = CASES[task, seed]
    press = task == "press_by_number"
    manager = env.scene_manager.layout_manager
    names = {label: manager.get_instance_name(0,label=label) for label in labels}
    ratios = {label: watch_button(env, motion, label) for label in labels} if press else {}
    contacts, pending = [], {}
    events = read_events(folder/"observation_phases/events.jsonl")
    approaches = [e for e in events if e["type"] == "precision_execution" and "commanded_xyz_m" in e]
    drift = []
    previous_recorded_tcp = {}
    stateful_step = 0
    for row in read_events(folder/"calls.jsonl"):
        if not row["stateful"]:
            continue
        stateful_step += 1
        op, p = row["tool"], row["kwargs"]
        arm = p.get("arm")
        if op == "move_pose":
            xyz = np.array(p["xyz"])
            start = motion.tcp(arm)
            if xyz[2] <= TABLE_Z+.065 and start[2] > xyz[2]+.003:
                points = {}
                for label, name in names.items():
                    pt,h,_ = geometry(env,name)
                    pt[2] = pt[2]+h/2 if press else max(TABLE_Z+.015,pt[2])
                    points[label] = pt
                event = next((e for e in approaches if e["arm"]==arm and
                              np.allclose(e["commanded_xyz_m"], xyz, atol=.00005)), {})
                if event:
                    approaches.remove(event)
                ref = event.get("reference") or {}
                text = ref.get("target","").lower()
                matches = [label for label,aliases in labels.items() if any(a in text for a in aliases)]
                label = matches[0] if len(matches)==1 else min(points,key=lambda k: np.linalg.norm(xyz[:2]-points[k][:2]))
                estimated = event.get("estimated_contact_xyz_m")
                if press and estimated is None and ref:
                    estimated = [*ref["xyz_m"][:2],ref["top_z_m"]]
                if not press:
                    estimated = xyz.tolist()
                diff = None if estimated is None else 1000*(np.asarray(estimated)-points[label])
                prior = previous_recorded_tcp.get(arm)
                rec = {"prefix_max_tcp_difference_mm":float(max(drift,default=0.)),
                       "precontact_arm_difference_mm":None if prior is None else float(1000*np.linalg.norm(start-prior)),
                       "index":row["index"], "label":label,"association":"text" if len(matches)==1 else "nearest",
                       "truth_xyz_m":points[label].tolist(),"estimate_xyz_m":estimated,
                       "height_error_mm":float(diff[2]) if diff is not None else None,
                       "error_3d_mm":float(np.linalg.norm(diff)) if diff is not None else None,
                       "command_xy_error_mm":float(1000*np.linalg.norm(xyz[:2]-points[label][:2])),
                       "arm":arm, "operation":event.get("operation")}
                pending[arm] = rec
                if press:
                    for series in ratios.values():
                        series.clear()
            elif arm in pending and xyz[2] > start[2]+.008 and not press:
                pending.pop(arm)
        if op == "grip" and arm in pending:
            if p["gripper"] > 0 and not press:
                contacts.append(pending.pop(arm))
            elif p["gripper"] < 0:
                pending.pop(arm)
        result = motion.execute(op,p)["result"]
        recorded = row.get("summary") or {}
        if result.get("final_xyz") and recorded.get("final_xyz"):
            previous_recorded_tcp[arm] = np.asarray(recorded["final_xyz"])
            drift.append(1000*np.linalg.norm(np.subtract(result["final_xyz"], recorded["final_xyz"])))
        if press and op=="move_pose" and arm in pending and xyz[2] > start[2]+.008:
            rec = pending.pop(arm)
            series = ratios[rec["label"]]
            rec["retreat_index"] = row["index"]
            rec["outcome_feedback"] = next((e["status"] for e in events if e["type"] == "contact_outcome"
                                            and e["arm"] == arm and e["after_step"] == stateful_step), None)
            rec["press_cycle"] = bool(series and min(series)<.5 and series[-1]>.9)
            contacts.append(rec)
    return {"task":task,"seed":seed,"contacts":contacts,
            "max_replay_tcp_difference_mm":float(max(drift,default=0.))}


if __name__ == "__main__":
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode",type=Path,required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    add_zero_delay_kit_args(args)
    app = AppLauncher(args).app
    try:
        saved = json.loads((args.episode/"result.json").read_text())
        env = make_environment(app,saved["task"],need_planner=False)
        try:
            report = score_contacts(env,args.episode,saved["task"],saved["seed"])
            (args.episode/"contact-truth.json").write_text(json.dumps(report,indent=2)+"\n")
        finally:
            env.close()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
