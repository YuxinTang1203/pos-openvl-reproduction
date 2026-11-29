"""Paired replay with independent part segmentation and one conditional wrist exposure."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from evaluate import masks, ROOT, SCENES, calibrated_view, rough_target, match, save
from multi_candidate import edge_candidates
from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.locked_mug_handle import handle_region, point_on_handle

out=ROOT/"locked"/"verified"
out.mkdir(exist_ok=True)

def read(path):
    return json.loads(path.read_text())

def replay(scene,i,sam):
    directory=SCENES[scene]
    frame=directory/"home_cam_head.png"
    head=Image.open(frame).convert("RGB")
    cup=masks(scene,frame)[i]
    original=read(ROOT/"locked"/"results"/f"{scene}-{i}.json")["head"]["xy"]
    _,outline=handle_region(head,cup,sam)
    Image.fromarray(outline).save(out/f"{scene}-{i}-head.png")
    row=dict(scene=scene,index=i,original=original,head_verified=point_on_handle(original,outline),
             head_region_px=int(np.count_nonzero(outline)),xy=None,wrist=None)
    if row["head_verified"]:
        row["xy"]=original
        return row
    hm=read(directory/"home.json")["home"]["cameras"]["cam_head"]
    hv=calibrated_view(hm)
    anchor=rough_target(hv,np.median(np.argwhere(cup),axis=0))
    shots=read(directory/"locked-views.json")[i]
    wm=shots.get("close",shots["check"])["cameras"]["cam_right_wrist"]
    frame=directory/wm["image"]
    wrist=Image.open(frame).convert("RGB")
    wv=calibrated_view(wm)
    y,x,depth=wv.project(anchor)
    choices=[]
    for mask in masks(scene,frame):
        rc=np.argwhere(mask)
        ray=wv.rays(*np.median(rc,axis=0))
        gap=np.linalg.norm(np.cross(ray,anchor-wv.pos))/np.linalg.norm(ray)
        if depth>0 and gap<=.075:
            choices.append((np.linalg.norm(rc-[y,x],axis=1).min(),mask))
    choices.sort(key=lambda pair:pair[0])
    w=row["wrist"]=dict(frame=wm["image"],status="no_unique_instance",matches=[])
    if not choices or (len(choices)>1 and choices[1][0]-choices[0][0]<4):
        return row
    material,woutline=handle_region(wrist,choices[0][1],sam)
    Image.fromarray(woutline).save(out/f"{scene}-{i}-wrist.png")
    w["region_px"]=int(np.count_nonzero(woutline))
    if not material.any():
        w["status"]="no_handle_region"
        return row
    grays=[cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY) for im in (wrist,head)]
    candidates=edge_candidates(grays[0],material,interior=True)
    if not candidates:
        candidates=edge_candidates(grays[0],material)
    good=[]
    for p in candidates:
        r=match(p,[wv,hv],grays,[wm,hm],anchor)
        w["matches"].append(r)
        if r["xyz_m"] is None:
            continue
        xy=r["forward"]["rc"][::-1]
        if not point_on_handle(xy,outline if outline.any() else cv2.dilate(cup.astype(np.uint8),np.ones((9,9),np.uint8))):
            continue
        good.append((min(r[k]["correlation"] for k in ("forward","reverse")),xy))
    w["status"]="accepted" if good else "no_verified_correspondence"
    if good:
        row["xy"]=max(good,key=lambda pair:pair[0])[1]
    return row

if __name__=="__main__":
    sam=LocalSam3(checkpoint=str(ROOT.parents[2]/"assets/sam3.pt"),cuda_device=0)
    for n in (2,3,4):
        for i in range(3):
            scene=f"hang-{n}"
            row=replay(scene,i,sam)
            save(out/f"{scene}-{i}.json",row)
            print(scene,i,row["xy"],row["wrist"] and row["wrist"]["status"],flush=True)
