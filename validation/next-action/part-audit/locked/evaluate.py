"""Replay the conditional camera branch. All inputs to perception are public RGB/geometry."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image
from masks import ROOT, SCENES, key
from infer import save, ask_image_json
from pyrualean.locked_mug_handle import distinct_mugs, point_in_crop
sys.path.insert(0,str(ROOT.parents[1]/"active-mug-views"))
from multi_candidate import calibrated_view, rough_target, match

def masks(scene, frame):
    with np.load(key(scene,frame)) as values:
        return distinct_mugs(list(values.values()))

def run(item, *, withhold_head=False):
    n,i=item
    scene=f"hang-{n}"
    d=SCENES[scene]
    directory = "withheld-head" if withhold_head else "results"
    dest=ROOT/"locked"/directory/f"{scene}-{i}.json"
    if dest.exists(): return
    h=d/"home_cam_head.png"
    hm=masks(scene,h)
    if len(hm)!=3: raise ValueError(f"Ambiguous head lock in {scene}")
    image=Image.open(h).convert("RGB")
    head=({"xy":None, "status":"withheld_for_branch_test"} if withhold_head
          else point_in_crop(image,hm[i],ask_image_json))
    result={"scene":scene,"index":i,"head":head,"xy":head["xy"],"wrist":None}
    if not head["xy"]:
        meta=json.loads((d/"home.json").read_text())["home"]["cameras"]["cam_head"]
        hv=calibrated_view(meta)
        center=np.median(np.argwhere(hm[i]),axis=0)
        target=rough_target(hv,center)
        shots=json.loads((d/"locked-views.json").read_text())[i]
        wm=shots.get("close",shots["check"])["cameras"]["cam_right_wrist"]
        wrist=Image.open(d/wm["image"]).convert("RGB")
        wv=calibrated_view(wm)
        row,col,depth=wv.project(target)
        choices=[]
        for m in masks(scene,d/wm["image"]):
            pts=np.argwhere(m)
            ray=wv.rays(*np.median(pts,axis=0))
            gap=np.linalg.norm(np.cross(ray,target-wv.pos))/np.linalg.norm(ray)
            if depth>0 and gap<=.075:
                choices.append((np.min(np.linalg.norm(pts-[row,col],axis=1)),m))
        choices.sort(key=lambda c:c[0])
        w={"frame":wm["image"],"xy":None,"status":"ambiguous_or_missing_wrist_instance"}
        if choices and (len(choices)==1 or choices[1][0]-choices[0][0]>=4):
            w.update(point_in_crop(wrist,choices[0][1],ask_image_json))
            if w["xy"]:
                grays=[cv2.cvtColor(np.array(im),cv2.COLOR_RGB2GRAY) for im in (wrist,image)]
                match_result=match(w["xy"][::-1],[wv,hv],grays,[wm,meta],target)
                w["match"]=match_result
                if match_result["xyz_m"] is not None:
                    y,x=match_result["forward"]["rc"]
                    if cv2.dilate(hm[i].astype('uint8'),np.ones((9,9),np.uint8))[round(y),round(x)]:
                        result["xy"]=[x,y]
        result["wrist"]=w
    save(dest,result)
    print(scene,i,result["xy"],flush=True)

if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,[(n,i) for n in (2,3,4) for i in range(3)]))
