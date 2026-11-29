"""Aim a calibrated wrist towards a handle from an elevated, offset viewpoint."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from views import calibrated_view, kin, rough_target, sight


def pose_for_handle(head, handle_rc, object_rc, home, *, verification=False):
    target = rough_target(head, handle_rc)
    radial = target-rough_target(head, object_rc)
    radial /= max(np.linalg.norm(radial), 1e-6)
    direction = head.pos-target
    direction /= np.linalg.norm(direction)
    # View from the head-facing side with a lateral baseline towards the handle.
    direction += .48*radial
    distance = .36
    if verification:
        direction += .65*np.array([-radial[1],radial[0],0.])
        distance = .30
    position = target + distance*direction/np.linalg.norm(direction)
    limits = np.array(kin.JOINT_LIMITS)
    def residual(q):
        flange = kin.fk("right", q)
        wrist = sight.wrist_view([*flange[:3,3], *kin.quat_wxyz(flange[:3,:3])])
        local = (target-wrist.pos) @ wrist.rot
        return np.r_[1.5*local[:2],wrist.pos-position,.4*(local[2]+distance),
                     2*max(0,kin.TABLE_Z+.15-kin.tcp(flange)[2]),.008*(q-home)]
    starts = [[0,.45,.35,0,0,0],[.6,1.9,1.3,.4,0,0],[-.3,1.1,.7,-.5,-.5,0]]
    fits=[least_squares(residual,s,bounds=(limits[:,0],limits[:,1])) for s in starts]
    return min(fits,key=lambda fit:fit.cost).x


def collect(out, home, initial, move, snapshot, env):
    reference=Path(__file__).resolve().parent/"run-active"
    previous=json.loads((reference/"results.json").read_text())
    capture=json.loads((reference/"capture.json").read_text())
    rows=[]
    for i,(row,trial) in enumerate(zip(previous,capture["targets"],strict=True)):
        original=trial.get("active_capture",capture["home"])
        head=calibrated_view(original["cameras"]["cam_head"])
        mask=np.array(Image.open(reference/f"candidate-handle-mask-{i}.png"))
        handle_rc=np.median(np.argwhere(mask>0),axis=0)
        goal=pose_for_handle(head,handle_rc,row["centers_rc"][0],initial["right"])
        before=int(env.take_action_cnt[0])
        move(initial["right"],goal)
        shot=snapshot(f"handle{i}",("cam_head","cam_right_wrist"))
        rows.append(dict(query=row["query"],handle_rc=handle_rc.tolist(),capture=shot,
                         steps=int(shot["step"])-before))
        (out/"handle-captures.json").write_text(json.dumps(rows,indent=2))
        actual=np.asarray(shot["robot_state"]["right_arm_joint_state"])[:6]
        move(actual,initial["right"])
