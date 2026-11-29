"""Ground an ordered transport plan in RGB and verify contacts with RGB and proprioception."""
import time
from contextlib import contextmanager

import cv2
import numpy as np

from . import contact_motion
from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools
from .hosts.robodojo_native import _png
from .task_relations import ask_image_json


class Reobserve(ValueError):
    """An execution stage needs a new observation and a fresh policy decision."""


def pixel(value, shape):
    xy = np.asarray(value, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all() or min(xy)<0 or max(xy)>1000:
        raise Reobserve("unresolved image point")
    return np.rint(xy[::-1] * (np.array(shape[:2])-1) / 1000).astype(int)


def plane(rc, z):
    xy, ok = sight.head_view().on_plane(np.array([rc[0]]), np.array([rc[1]]), z)
    if not ok[0]:
        raise Reobserve("ray outside workspace")
    return np.r_[xy[0], z]


def choose_mask(guard, image, query, rc):
    sam = guard.primitives.sam3_client
    candidates = sam.segment_all(image, text_prompt=query, min_score=.15)
    ranked = []
    for obj in candidates:
        mask = np.asarray(obj.mask, bool)
        coords = np.argwhere(mask)
        if len(coords)<12 or len(coords)>mask.size*.45:
            continue
        distance = np.sqrt(np.min(np.sum((coords-rc)**2, axis=1)))
        ranked.append((distance, np.linalg.norm(coords.mean(axis=0)-rc), obj))
    if ranked:
        distance, _, obj = min(ranked, key=lambda entry:entry[:2])
        if distance <= image.shape[1]*.05:
            return obj
    obj = sam.segment(image, point=rc.tolist(), min_score=.2)
    if obj.found and obj.mask[tuple(rc)] and 12 <= obj.mask.sum() <= obj.mask.size*.20:
        return obj
    raise Reobserve("no local instance for "+query)


def geometry(guard, obj):
    obs = tools._obs(guard.primitives)
    geo = tools._locate_mask_result(guard.primitives, obs, "cam_head", obj.mask, text_prompt=None,
                                    score=float(obj.score or 0), min_score=.15)
    if not geo.get("center_xyz"):
        raise Reobserve("instance lacks metric geometry")
    return geo


def opening_center(image, rc, mask):
    ys, xs = np.where(mask)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    roi = gray[ys.min():ys.max()+1, xs.min():xs.max()+1]
    contours, _ = cv2.findContours(cv2.Canny(roi, 35, 95), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    options = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        x,y,w,h = cv2.boundingRect(contour)
        if not (6 <= area <= .12*roi.size and perimeter and 4*np.pi*area/perimeter**2 >= .38
                and min(w,h)>=3 and max(w,h)<=3*min(w,h)):
            continue
        center = np.array([ys.min()+y+(h-1)/2, xs.min()+x+(w-1)/2])
        distance = np.linalg.norm(rc-center)
        if distance <= max(8, .6*max(w,h)):
            options.append((distance,center))
    if not options:
        raise Reobserve("opening boundary unresolved")
    return min(options,key=lambda item:item[0])[1]


@contextmanager
def approach_feedback(guard, arm, near_z):
    prim = guard.primitives
    old = [getattr(prim,k,None) for k in ("contact_frame","contact_stop","contact_slow_z")]
    heights = []
    def observe(obs):
        q = tools._joints(tools._shown(obs), arm)
        heights.append(float(kin.tcp(kin.fk(arm,q))[2]))
    def stalled():
        return len(heights)>=4 and heights[-1]<=near_z and np.ptp(heights[-4:])<.0008
    prim.contact_frame, prim.contact_stop, prim.contact_slow_z = observe, stalled, near_z
    try:
        yield
    finally:
        prim.contact_frame, prim.contact_stop, prim.contact_slow_z = old


def execute(guard, deadline):
    robo = guard.robo
    image = robo.image("cam_head")
    task = robo.state().task
    prompt = f"""Instruction: {task}
Compile visible objects and transport actions into an ordered JSON plan. Use real instances in the
unmarked image. For each requested object supply one step with query (a short visual noun phrase for
segmenting the entire object), grasp (point inside the graspable body, away from fragile ends),
rise_m (requested lift in metres, or 0.10 for transport). If the item must enter an opening,
also supply tip (the inserting end, opposite the capped/blunt end), receiver (short visual noun
phrase), and opening (center of one vacant opening). Assign distinct openings. Otherwise omit those
three fields. All points are [x,y] on the full image in 0..1000, origin top left. Set home true
if the sequence ends by returning the arms after releasing the objects. Output
{{"steps":[...],"home":true or false}}. Empty steps if unsupported."""
    plan = ask_image_json(_png(image),prompt)
    log = guard.phases.event
    log("transport_plan", plan=plan)
    steps = plan.get("steps")
    if not isinstance(steps,list) or not 1<=len(steps)<=12:
        return "reobserve: unsupported plan"
    history = []
    def move(point, arm, pitch, yaw, grip, *, slow=False, roll=0):
        if time.monotonic()>=deadline or robo.state().truncated:
            raise Reobserve("budget")
        params = dict(arm=arm,pitch=pitch,yaw=yaw,roll=roll,gripper=grip,path="auto")
        if slow:
            with approach_feedback(guard,arm,float(point[2])+.018):
                result = guard.native_move(list(point),**{**params,"path":"line"})
        else:
            result = guard.native_move(list(point),**params)
        if result.ik_error or np.linalg.norm(np.subtract(result.final_xyz,point)) > (.017 if slow else .025):
            raise Reobserve("motion incomplete: "+str(result.ik_error or result.final_xyz))
        return result
    try:
        for index, step in enumerate(steps):
            if not isinstance(step,dict) or not isinstance(step.get("query"),str):
                raise Reobserve("invalid object description")
            rc = pixel(step["grasp"], image.shape)
            image = robo.image("cam_head")
            obj = choose_mask(guard,image,step["query"],rc)
            geo = geometry(guard,obj)
            center = np.asarray(geo["center_xyz"],float)
            center[2] = max(center[2], kin.TABLE_Z+kin.TIP_OFFSET-kin.TCP_OFFSET+.004)
            mask = np.asarray(obj.mask,bool)
            if mask[tuple(rc)]:
                suggested = plane(rc,center[2])
                if np.linalg.norm(suggested[:2]-center[:2])<=.025:
                    center[:2] = .5*(suggested[:2]+center[:2])
            yaw = float(geo["grasp_yaw"])
            target = None
            if "opening" in step:
                slot_rc = pixel(step["opening"], image.shape)
                receiver = choose_mask(guard,image,step["receiver"],slot_rc)
                target = plane(opening_center(image,slot_rc,receiver.mask),geometry(guard,receiver)["top_z"])
                tip_rc = pixel(step["tip"],image.shape)
                coords = np.argwhere(mask)
                tip_rc = coords[np.argmin(np.linalg.norm(coords-tip_rc,axis=1))]
                tip = plane(tip_rc, center[2])
            arms = sorted(kin.ARMS,key=lambda side:np.linalg.norm(np.array(robo.state().arm(side).tcp_pos)[:2]-center[:2]))
            selection = None
            for side in arms:
                current = robo.state().arm(side).joints
                home = {side: robo.state(0).arm(side).joints}
                for angle in (yaw, (yaw+360)%360-180):
                    above,_ = tools._target(side,current,center+[0,0,.08],90,angle,0)
                    pre,_,error,note = tools._plan(side,current,above,"auto",home)
                    if error or note or not pre:
                        continue
                    close,_ = tools._target(side,pre[-1],center,90,angle,0)
                    path,_,error,note = tools._plan(side,pre[-1],close,"line",home)
                    if path and not error and not note:
                        selection = (side,angle)
                        break
                if selection:
                    break
            if selection is None:
                raise Reobserve("no reachable approach and closure pose")
            arm,yaw = selection
            surface = np.r_[center[:2],geo["top_z"]]
            track = contact_motion.SurfaceTrack(image,mask,surface,"grasp",np.zeros_like(mask))
            log("transport_approach", index=index, arm=arm, query=step["query"], center=center.tolist(),
                destination=None if target is None else target.tolist())
            move(center+[0,0,.08],arm,90,yaw,robo.OPEN)
            move(center,arm,90,yaw,robo.OPEN,slow=True)
            grasp_pose = robo.state().arm(arm)
            grip = robo.set_gripper(arm,robo.CLOSE)
            if not grip.holding:
                raise Reobserve("empty closure")
            start = np.array(grasp_pose.tcp_pos)
            if target is not None:
                local_tip = kin.rot_from_quat(grasp_pose.eef_quat).T @ (tip-start)
            lift = guard.motion_with_frames(guard.native_move,(start+[0,0,.045]).tolist(),
                     dict(arm=arm,pitch=90,yaw=yaw,roll=0,gripper=robo.CLOSE,path="line"), track,lift_start=start)
            travel = np.asarray(lift.final_xyz)-start
            status = track.status("grasp",travel)
            if status != "confirmed" and travel[2]>.025:
                r,c,_ = sight.head_view().project(surface+travel)
                candidate = choose_mask(guard,robo.image("cam_head"),step["query"],np.rint([r,c]).astype(int).clip([0,0],np.array(image.shape[:2])-1))
                old_rc=np.argwhere(mask).mean(axis=0)
                new_rc=np.argwhere(candidate.mask).mean(axis=0)
                rr,cc,_=sight.head_view().project(surface)
                predicted=np.array([r-rr,c-cc])
                if np.linalg.norm(new_rc-old_rc-predicted)<.45*np.linalg.norm(predicted) and .45<candidate.mask.sum()/mask.sum()<1.7:
                    status="confirmed"
            log("transport_lift",index=index,arm=arm,status=status,travel=travel.tolist())
            if travel[2]<.025 or status!="confirmed":
                raise Reobserve("lift lacks visible object following")
            rise=float(step.get("rise_m",.1))
            if not np.isfinite(rise) or not 0<rise<=.3:
                raise Reobserve("invalid lift distance")
            raised = start+[0,0,max(.105,rise+.008)]
            move(raised,arm,90,yaw,robo.CLOSE)
            if target is not None:
                roll=0 if local_tip[2]<0 else 180
                rot=kin.orientation(0,0,roll)
                offset=rot@local_tip
                hover=target-offset+[0,0,.035]
                move(np.r_[center[:2],max(raised[2],hover[2]+.03)],arm,0,0,robo.CLOSE,roll=roll)
                move(hover,arm,0,0,robo.CLOSE,roll=roll)
                state=robo.state().arm(arm)
                predicted_tip=np.asarray(state.tcp_pos)+kin.rot_from_quat(state.eef_quat)@local_tip
                r,c,_=sight.head_view().project(predicted_tip)
                held=choose_mask(guard,robo.image("cam_head"),step["query"],np.rint([r,c]).astype(int).clip([0,0],np.array(image.shape[:2])-1))
                pts=np.argwhere(held.mask)
                # Bottom silhouette of the held object in the fixed, oblique camera.
                edge=pts[pts[:,0]>=np.percentile(pts[:,0],95)].mean(axis=0)
                measured=plane(edge,predicted_tip[2])
                correction=target[:2]-measured[:2]
                if np.linalg.norm(correction)>.025:
                    raise Reobserve("tip association conflicts with held pose")
                hover[:2]+=correction
                move(hover,arm,0,0,robo.CLOSE,roll=roll)
                depth=min(.045,max(.012,.7*np.linalg.norm(local_tip)),max(0,target[2]-kin.TABLE_Z-.003))
                seated=hover-[0,0,.035+depth]
                move(seated,arm,0,0,robo.CLOSE,slow=True,roll=roll)
                log("transport_release",index=index,arm=arm,opening=target.tolist(),correction=correction.tolist())
                robo.set_gripper(arm,robo.OPEN)
                move(hover+[0,0,.03],arm,0,0,robo.OPEN,roll=roll)
                r,c,_=sight.head_view().project(target)
                hint=np.rint([r,c]).astype(int).clip([0,0],np.array(image.shape[:2])-1)
                first=choose_mask(guard,robo.image("cam_head"),step["query"],hint)
                robo.home(arm)
                second=choose_mask(guard,robo.image("cam_head"),step["query"],hint)
                a,b=np.argwhere(first.mask),np.argwhere(second.mask)
                stable=(np.linalg.norm(a.mean(axis=0)-b.mean(axis=0)) < 5
                        and np.linalg.norm(b-hint,axis=1).min()<10)
                log("transport_support",index=index,stable=bool(stable))
                if not stable:
                    raise Reobserve("released object not visibly stable at destination")
            history.append(index)
        if plan.get("home"):
            robo.home()
        return "program_complete"
    except (Reobserve, KeyError, TypeError, ValueError) as exc:
        log("transport_reobserve", completed=history, reason=str(exc))
        return f"reobserve after stages {history}: {exc}"
