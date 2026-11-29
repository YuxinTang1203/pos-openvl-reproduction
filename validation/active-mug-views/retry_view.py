"""One bounded retry after missing correspondence, never after contradictory evidence."""
import numpy as np
from scipy.optimize import least_squares
from heldout import read, save
from views import calibrated_view, kin, sight


def retry_pose(previous, failed, target):
    cam=calibrated_view(previous["cameras"]["cam_right_wrist"])
    miss=calibrated_view(failed["cameras"]["cam_right_wrist"])
    target=np.asarray(target)
    direction=cam.pos-target
    distance=np.linalg.norm(direction)
    direction/=distance
    # Move laterally from the successful observation, choosing the side away from the failed view.
    lateral=cam.rot[:,0]-direction*np.dot(cam.rot[:,0],direction)
    lateral/=np.linalg.norm(lateral)
    if np.dot(lateral,miss.pos-cam.pos)>0: lateral=-lateral
    position=cam.pos+.07*lateral
    initial=np.asarray(previous["robot_state"]["right_arm_joint_state"])[:6]
    limits=np.array(kin.JOINT_LIMITS)
    def residual(q):
        flange=kin.fk("right",q)
        view=sight.wrist_view([*flange[:3,3],*kin.quat_wxyz(flange[:3,:3])])
        # Preserve the target's image location and approximate scale.
        local=(target-view.pos)@view.rot
        old=(target-cam.pos)@cam.rot
        return np.r_[view.pos-position,local-old,.10*(view.rot[:,0]-cam.rot[:,0]),
                     2*max(0,kin.TABLE_Z+.12-kin.tcp(flange)[2]),.005*(q-initial)]
    return least_squares(residual,np.clip(initial,limits[:,0],limits[:,1]),bounds=(limits[:,0],limits[:,1])).x


def acquire_retry(out,initial,move,snapshot):
    shots=[]
    for i,(row,object_view,used) in enumerate(zip(read(out/"locked/results.json"),read(out/"object-views.json"),read(out/"locked-views.json"),strict=True)):
        shot=None
        if row["check"] and row["check"]["reason"]=="no_match":
            previous=used["close"] if row["branch"]=="change_view" else object_view
            goal=retry_pose(previous,used["check"],row["best"]["xyz_m"])
            move(initial["right"],goal)
            shot=snapshot(f"locked/retry{i}",("cam_head","cam_right_wrist"))
            move(np.asarray(shot["robot_state"]["right_arm_joint_state"])[:6],initial["right"])
        shots.append(shot)
    save(out/"retry-views.json",shots)
