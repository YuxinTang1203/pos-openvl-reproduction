"""Acquire held-out views using saved policy decisions; physics poses are for scoring only."""
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2))


def acquire(stage, layout, out, home, initial, move, snapshot, env):
    from handle_view import pose_for_handle
    from views import calibrated_view,plan
    if stage=="home":
        save(out/"home.json",dict(layout=layout,home=home))
        return
    if stage=="retry":
        from retry_view import acquire_retry
        acquire_retry(out,initial,move,snapshot)
        return
    if stage=="locked":
        result=[]
        for i,r in enumerate(read(out/"locked/plan.json")):
            shots={}
            for key in ("close","check"):
                if key=="close" and r["first"] is not None: continue
                goal=pose_for_handle(calibrated_view(home["cameras"]["cam_head"]),r["handle_rc"],r["center"],initial["right"],verification=key=="check")
                move(initial["right"],goal)
                shots[key]=snapshot(f"locked/{key}{i}",("cam_head","cam_right_wrist"))
                actual=np.asarray(shots[key]["robot_state"]["right_arm_joint_state"])[:6]
                move(actual,initial["right"])
            result.append(shots)
        save(out/"locked-views.json",result)
        return
    rows=read(out/("home-points.json" if stage=="object" else "first.json"))
    result=[]
    for i,r in enumerate(rows):
        goal=None
        if stage=="object" and not r["fixed"].get("xyz_m") and r["center"] is not None:
            goal=plan(home["cameras"]["cam_head"],r["center"],initial["right"])
        if stage=="handle" and r["best"] is None and r["handle_rc"] is not None:
            goal=pose_for_handle(calibrated_view(home["cameras"]["cam_head"]),r["handle_rc"],r["center"],initial["right"])
        shot=None
        if goal is not None:
            move(initial["right"],goal)
            shot=snapshot(f"{stage}{i}",("cam_head","cam_right_wrist"))
            actual=np.asarray(shot["robot_state"]["right_arm_joint_state"])[:6]
            move(actual,initial["right"])
        result.append(shot)
    save(out/f"{stage}-views.json",result)
