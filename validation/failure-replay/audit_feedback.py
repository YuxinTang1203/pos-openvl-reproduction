"""Compare feedback on RGB frames; use separate physical columns only to score labels."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from pyrualean import contact_motion as cm
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts.sam3_service import RemoteSam3

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES={"miss":"../precision-active-view-ab/general_pickup-7/on","press":"final/press_by_number-1/on","stack":"final/stack_blocks-1/on","pickup":"general_pickup-7/on"}


def observation(folder,row):
    image=cv2.imread(str(folder/row["frame"]/"cam_head.png"))
    return {"vision":{"cam_head":{"color":cv2.cvtColor(image,cv2.COLOR_BGR2RGB)}},"state":row["state"]}


def flow_filters(obs, old):
    if not old:
        return None
    first, pts = old
    gray = cv2.cvtColor(obs["vision"]["cam_head"]["color"],cv2.COLOR_RGB2GRAY)
    last, ok, _ = cv2.calcOpticalFlowPyrLK(first,gray,pts,None)
    back,valid,_ = cv2.calcOpticalFlowPyrLK(gray,first,last,None)
    good = ok.ravel().astype(bool) & valid.ravel().astype(bool) & (np.linalg.norm(back[:,0]-pts[:,0],axis=1)<1.)
    x,y=np.rint(last[:,0]).astype(int).T
    good &= (x>=0)&(x<gray.shape[1])&(y>=0)&(y<gray.shape[0])
    before = int(good.sum())
    robot = sight.robot_pixels(sight.head_view(),obs["state"],own=None,scale=1.,between=False)
    good &= ~robot[np.clip(y,0,gray.shape[0]-1),np.clip(x,0,gray.shape[1]-1)]
    return {"round_trip":before,"visible":int(good.sum())}


def run(folder):
    case=folder.name.split("-")[0]
    archive=ROOT/"outputs/contact-execution-ab"/ARCHIVES[case]
    calls={x["index"]:x for x in map(json.loads,(archive/"calls.jsonl").read_text().splitlines())}
    events=[e for e in map(json.loads,(archive/"observation_phases/events.jsonl").read_text().splitlines()) if e["type"]=="precision_execution"]
    report=[]
    for window,group in groupby(json.loads((folder/"frames.json").read_text()),key=lambda r:r["window"]):
        rows=list(group)
        if case!="miss" and not folder.name.endswith("-negative"):
            end = rows[-1]["index"]
            last = [r for r in rows if r["index"] == end][:calls[end]["env_steps"]]
            rows = [r for r in rows if r["index"] != end] + last
        cmd=calls[window]["kwargs"]
        point=np.array(cmd["xyz"])
        ref=next((e.get("reference") for e in events if np.allclose(e["commanded_xyz_m"],point)),None)
        if ref: point[2]=ref["top_z_m"]
        obs=observation(folder,rows[0])
        img=obs["vision"]["cam_head"]["color"]
        rr,cc,_=sight.head_view().project(point)
        r,c=int(round(float(rr))),int(round(float(cc)))
        robot=sight.robot_pixels(sight.head_view(),obs["state"],own=None,scale=1.,between=False)
        path=folder/f"mask-{window}.png"
        if not path.exists():
            seg=RemoteSam3("http://127.0.0.1:47821").segment(img,point=[r,c],min_score=.2)
            cv2.imwrite(str(path),(np.asarray(seg.mask,bool) if seg.found else np.zeros(img.shape[:2],bool)).astype("uint8")*255)
        mask=cv2.imread(str(path),0)>0
        sam=SimpleNamespace(segment=lambda *a,**k:SimpleNamespace(found=bool(mask.any()),mask=mask))
        primitives=SimpleNamespace(env=SimpleNamespace(get_obs=lambda:obs),sam3_client=sam)
        kind="press" if case=="press" else "grasp"
        old=cm.begin_track(primitives,point,kind)
        reason=("seed_on_robot" if robot[r,c] else "no_target_mask" if not mask[r,c] else
                "mask_too_large" if mask.mean()>.1 else "under_three_features" if old is None else "tracks_initialized")
        # Compare touchdown and retreat evidence exactly at the command boundaries.
        down=after=None
        samples=[]
        tracker=cm.SurfaceTrack(img,mask,point,kind,robot) if hasattr(cm,"SurfaceTrack") else None
        rest=next(i for i,r0 in enumerate(rows) if r0["index"]==rows[-1]["index"])
        incomplete_release = None
        for j,row in enumerate(rows):
            obs=observation(folder,row)
            if j and tracker:
                tracker.update(obs["vision"]["cam_head"]["color"], np.subtract(row["tcp"],rows[rest-1]["tcp"])
                               if j>=rest and kind=="grasp" else None)
            if (kind=="press" and j==rest and min(x["ratio"] for x in rows[:rest])<.5
                    and row["ratio"]<=.9):
                incomplete_release = {"frame":row["frame"], "ratio":row["ratio"],
                                      "status":tracker.status(kind,None)}
            delta=cm.displacement(primitives,old) if old else None
            if row["index"]==window: down=delta
            after=delta
            samples.append({"frame":row["frame"],"call":row["index"],"old_flow_counts":flow_filters(obs,old),"old_displacement_px":None if delta is None else delta.tolist(),
                            "new_evidence":tracker.last if tracker else None})
        travel=np.subtract(rows[-1]["tcp"],rows[rest-1]["tcp"])
        truth=(min(x["ratio"] for x in rows)<.5 and rows[-1]["ratio"]>.9 if kind=="press" else
               rows[-1]["truth_xyz"][2]-rows[0]["truth_xyz"][2]>.05 and np.linalg.norm(np.subtract(rows[-1]["truth_xyz"],rows[-1]["tcp"]))<.085)
        report.append(dict(window=window,truth=bool(truth),kind=kind,reason=reason,old_features=len(old[1]) if old else 0,
                           old_down=None if down is None else down.tolist(),old_after=None if after is None else after.tolist(),
                           old_status=cm.event_status(kind,point,down,after,travel),
                           status=tracker.status(kind,travel) if tracker else None,
                           incomplete_release=incomplete_release, samples=samples))
    (folder/"audit.json").write_text(json.dumps(report,indent=1))
    print(folder.name,[(r["window"],r["truth"],r["reason"],r["old_status"],r["status"]) for r in report],flush=True)


if __name__=="__main__":
    import sys
    for name in sys.argv[1:]: run(Path(name))
