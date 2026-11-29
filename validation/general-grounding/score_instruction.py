"""Offline human annotation of the interaction selected by the planner in each image.
No evaluation annotations are imported by plan, locate, or inspect.
"""
import cv2
import numpy as np
from score import root,load,inside,center
import json
labels=load(root/"pickup-reference.json")
receivers=load(root/"reference.json")
wrists=load(root/"wrist-reference.json")
rows=[]
for scene,annot in labels.items():
    d=root/scene/"instruction-only"
    r=load(d/"result.json")
    b=load(d/"native.json")
    decision=r["final"]
    # These alternate annotation sets grade the selected roles after inference.
    if scene=="plug_in_charger-0":
        sites=[[[412,297],[414,297],[415,303],[413,303]],[[418,296],[420,296],[421,303],[419,303]]]
    elif scene=="plug_in_charger-1":
        sites=receivers[scene]["sites"]
    else:
        sites=[annot["site"]]
    xy=center(b["part"]) or center(b["object"])
    cam=decision["camera"]
    visible_sites=sites
    if cam!="cam_head":
        if scene=="plug_in_charger-1":
            visible_sites=[(np.asarray(p)*4/3).tolist() for p in wrists[scene][cam]]
        else:
            visible_sites=[annot["right"]] if cam=="cam_right_wrist" and annot["right"] else []
    obj=receivers[scene]["object"] if scene=="plug_in_charger-1" else annot["site"]
    object_regions=[obj]
    if scene.startswith("play_Xylophone"):
        # Include the striking end of the tool for the coarse object score.
        x,y=(374,270) if scene.endswith("-0") else (132,219)
        object_regions.append([[x-6,y-6],[x+6,y-6],[x+6,y+6],[x-6,y+6]])
    aim=r["query"]["aim_xy"]
    row=dict(scene=scene,query=r["query"],planner_object_hit=inside([.64*aim[0],.48*aim[1]],object_regions),
             coarse_xy=center(b["object"]),coarse_hit=inside(center(b["object"]),object_regions),
             baseline_xy=xy,baseline_hit=inside(xy,sites),final_xy=decision["xy"],camera=cam,
             switched=r["alternate"] is not None,final_hit=inside(decision["xy"],visible_sites))
    def with_margin(pt, regions):
        return pt is not None and any(cv2.pointPolygonTest(np.asarray(poly,np.float32),tuple(pt),True)>=-2 for poly in regions)
    row["baseline_within_2px"]=with_margin(xy,sites)
    row["final_within_2px"]=with_margin(decision["xy"],visible_sites)
    rows.append(row)
keys=("planner_object_hit","coarse_hit","baseline_hit","final_hit","switched","baseline_within_2px","final_within_2px")
summary={k:sum(r[k] for r in rows) for k in keys}
out=dict(summary=summary,rows=rows)
(root/"instruction-only-scores.json").write_text(json.dumps(out,indent=2))
print(summary)
for r in rows: print(r["scene"],r["planner_object_hit"],r["baseline_hit"],r["final_hit"],r["switched"])
checks=[]
for scene in ("deposit_coin-0","play_Xylophone-0","plug_in_charger-0"):
    data=load(root/scene/"right-first/result.json")
    decision=data["final"]
    hit=decision["camera"]=="cam_head" and inside(decision["xy"],receivers[scene]["sites"])
    checks.append(dict(scene=scene,requested_view=data["head"]["needs_view"],first=data["head"]["raw"],
                       final=decision["xy"],hit=hit))
(root/"right-first-scores.json").write_text(json.dumps(checks,indent=2))
print(checks)
