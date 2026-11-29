"""Score actual target following, rim approaches and final seated tubes in the evaluator."""
import json
from pathlib import Path

import numpy as np
from run_transport import ROOT
from score_heldout_feedback import arm_point, read
from pyrualean.hosts import robodojo_kinematics as kin


def score(folder):
    meta=json.loads((folder/"result.json").read_text())
    official,=(folder/"bench/eval_result").rglob("_result.json")
    detail,=json.loads(official.read_text())["details"].values()
    assert detail["layout_id"] == meta["seed"]
    raw=folder/"bench/native-feedback-truth.jsonl"
    calls=[c for c in read(folder/"calls.jsonl") if c["stateful"]]
    frames={r["step"]:r for r in read(raw)} if raw.exists() else {}
    n=max(frames,default=0)
    assert not frames or sorted(frames)==list(range(n+1))
    assert abs(sum((c["env_steps"] or 0) for c in calls)-n)<=1
    names=["target"] if meta["task"]=="general_pickup" else ["tube0","tube1","tube2"]
    spans=[]
    active={}
    end=0
    for c in calls:
        begin=end
        end+=c["env_steps"] or 0
        p=c["kwargs"]
        side=p.get("arm","right")
        if not c["env_steps"] or side not in kin.ARMS:
            continue
        cmd=p.get("gripper",0)
        if cmd<0 and side in active:
            spans.append((side,active.pop(side),begin))
        if cmd>0:
            active.setdefault(side,begin)
    spans.extend((side,j,n) for side,j in active.items())
    grasps=[]
    # A held target must rise with a closed gripper over a continuous lift.
    # Search from a local height minimum because some policies close on approach.
    for side,l,h in spans:
        tcp=np.array([arm_point(frames[i],side) for i in range(l,h+1)])
        if not len(tcp): continue
        best=None
        for name in names:
            pos=np.array([frames[i]["positions"][name] for i in range(l,h+1)])
            for j in range(len(tcp)-3):
                if np.linalg.norm(pos[j]-tcp[j])>.10:
                    continue
                valid=np.flatnonzero(tcp[j+3:,2]-tcp[j,2]>=.025)
                if not len(valid): continue
                k=j+3+int(valid[0])
                travel=tcp[k]-tcp[j]
                shift=pos[k]-pos[j]
                drift=np.max(np.linalg.norm((pos[j:k+1]-pos[j])-(tcp[j:k+1]-tcp[j]),axis=1))
                if shift[2]>=.7*travel[2] and drift<=.015:
                    sample=(j,name,k,float(drift))
                    if best is None or sample[0]<best[0]:
                        best=sample
                    break
        grasps.append(dict(arm=side,start=l,end=h,label=best[1] if best else None,
                           confirmed_frame=l+best[2] if best else None))
    stable={g["label"] for g in grasps if g["label"]}
    row=dict(task=meta["task"],layout=meta["seed"],variant=folder.name,success=detail["success"],
             score=detail.get("score"),status=meta["status"],native_steps=n,grasps=grasps,
             stable_targets=sorted(stable),targets=len(names))
    if len(names)>1:
        # Openings in the evaluator's rack coordinate frame; scoring only.
        local=np.array([[x,y,.03] for x in (-.072,-.036,0,.036,.072) for y in (-.018,.018)])
        approach={}
        hovering={}
        aligned=set()
        for name in names:
            previous=None
            for i,f in frames.items():
                rel=kin.rot_from_quat(f["orientations"]["slot"]).T @ (
                    np.array(f["positions"][name])-f["positions"]["slot"])
                rack=kin.rot_from_quat(f["orientations"]["slot"])
                occupied=set()
                for other in names:
                    if other!=name and all(f["seated"][other]):
                        position=rack.T @ np.subtract(f["positions"][other],f["positions"]["slot"])
                        occupied.add(int(np.argmin(np.linalg.norm(local[:,:2]-position[:2],axis=1))))
                available=[hole for j,hole in enumerate(local) if j not in occupied]
                xy=float(np.linalg.norm(np.asarray(available)[:,:2]-rel[:2],axis=1).min())
                held=any(g["label"]==name and g["confirmed_frame"]<=i<=g["end"] for g in grasps)
                if held and abs(rel[0])<=.1 and abs(rel[1])<=.045 and .03<=rel[2]<=.10:
                    hovering[name]=min(hovering.get(name,float("inf")),1000*xy)
                if (previous is not None and previous[2]>rel[2]+.0002 and .015<=rel[2]<=.05
                        and abs(rel[0])<=.1 and abs(rel[1])<=.045
                        and held):
                    approach[name]=min(approach.get(name,float("inf")),1000*xy)
                    axis=kin.rot_from_quat(f["orientations"][name])[:,1]
                    if xy<=.005 and axis@rack[:,2]>=np.cos(np.deg2rad(30)):
                        aligned.add(name)
                previous=rel
        row["over_rack_min_xy_mm"]=hovering
        row["rim_approach_min_xy_mm"]=approach
        row["rim_aligned_5mm_upright"]=sorted(aligned)
        row["final_depth_inside_upright"]={k:v for k,v in frames[n]["seated"].items()} if frames else {}
        seated=[name for name,checks in row["final_depth_inside_upright"].items() if all(checks)]
        row["seated"]=len(seated)
        released=[]
        for name in seated:
            closed_nearby=any(np.linalg.norm(arm_point(frames[n],side)-frames[n]["positions"][name])<.10
                              for side in active)
            recent=[f for j,f in frames.items() if j>=n-3]
            if (not closed_nearby and len(recent)>=3 and all(all(f["seated"][name]) for f in recent)
                    and max(np.linalg.norm(np.subtract(f["positions"][name],recent[-1]["positions"][name]))
                            for f in recent)<.005):
                released.append(name)
        row["released_stable_seated"]=released
    events=folder/"observation_phases/events.jsonl"
    row["controller_events"]=[e for e in read(events) if e["type"].startswith("transport_")] if events.exists() else []
    if len(names)>1 and frames:
        first=next((e for e in row["controller_events"] if e["type"]=="transport_approach" and e.get("destination")),None)
        if first is not None:
            rot=kin.rot_from_quat(frames[0]["orientations"]["slot"])
            holes=local@rot.T+frames[0]["positions"]["slot"]
            goal=np.array(first["destination"])
            hole=holes[np.argmin(np.linalg.norm(holes[:,:2]-goal[:2],axis=1))]
            row["first_planned_opening_error_mm"]={"xy":float(1000*np.linalg.norm(goal[:2]-hole[:2])),
                                                   "z_signed":float(1000*(goal[2]-hole[2]))}
    return row


if __name__=="__main__":
    rows=[score(p.parent) for p in sorted(ROOT.glob("*-*/*/result.json"))
          if list((p.parent/"bench/eval_result").rglob("_result.json"))]
    (ROOT/"scores.json").write_text(json.dumps(rows,indent=2))
    for r in rows:
        print(r["task"],r["layout"],r["variant"],r["success"],r["stable_targets"],r.get("seated"))
    aggregate=[]
    for task in sorted({r["task"] for r in rows}):
        for mode in ("baseline","transfer"):
            group=[r for r in rows if r["task"]==task and r["variant"]==mode]
            if not group:
                continue
            result=dict(task=task,variant=mode,layouts=[r["layout"] for r in group],
                        success=sum(r["success"] for r in group),episodes=len(group),
                        stable_targets=sum(len(r["stable_targets"]) for r in group),
                        targets=sum(r["targets"] for r in group),
                        returned_to_original_policy=sum(any(e["type"]=="transport_reobserve"
                            for e in r["controller_events"]) for r in group))
            if task=="insert_tubes":
                result.update(near_rim=sum(len(r["rim_approach_min_xy_mm"]) for r in group),
                              rim_aligned=sum(len(r["rim_aligned_5mm_upright"]) for r in group),
                              seated=sum(r["seated"] for r in group),
                              released_stable_seated=sum(len(r["released_stable_seated"]) for r in group))
            aggregate.append(result)
    (ROOT/"paired-summary.json").write_text(json.dumps(aggregate,indent=2))
