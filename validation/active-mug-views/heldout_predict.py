"""Run the frozen CPU Molmo and stereo stages on held-out observations."""
import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from heldout import read,save
from multi_candidate import calibrated_view,edge_candidates,handle_mask,match,rough_target
from views import measure

here=Path(__file__).resolve().parent
queries=read(here/"heldout-runs/queries.json")
def frames(folder, shot, second=None):
    out=[]
    for c,s in zip(("cam_head","cam_right_wrist"),(shot,second or shot)):
        m=s["cameras"][c]
        out.append((m,Image.open(folder/m["image"]).convert("RGB")))
    return [v[0] for v in out],[v[1] for v in out]

def evaluate(folder,i,head,secondary,center,mask):
    metas,images=frames(folder,head,secondary)
    grays=[cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY) for im in images]
    views=list(map(calibrated_view,metas))
    anchor=rough_target(views[0],center)
    results=[match(p,views,grays,metas,anchor) for p in edge_candidates(grays[0],mask,interior=True)]
    passed=[r for r in results if r["xyz_m"] is not None]
    best=max(passed,key=lambda r:min(r[k]["correlation"] for k in ("forward","reverse")),default=None)
    return best,len(results),len(passed)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["home","first","last"])
    mode=parser.parse_args().stage
    if mode!="last":
        from pyrualean.molmo_point import predict,load_model
        from pyrualean.part_grounding import crop_image
        from openvlharness.services.tools.zoom_in_image_by_bbox.tool import Zoom_In_Tool
        model=load_model(here.parents[1]/"assets/multiview/molmo2-er",low_vram=True)
    for layout,descriptions in queries.items():
        folder=here/"heldout-runs"/f"layout-{layout}"
        home=read(folder/"home.json")["home"]
        dest=folder/{"home":"home-points.json","first":"first.json","last":"final.json"}[mode]
        rows=read(dest) if dest.exists() else []
        if mode!="home":
            first=read(folder/"object-views.json")
            points=read(folder/"home-points.json")
        if mode=="last":
            old=read(folder/"first.json")
            extra=read(folder/"handle-views.json")
        for i,q in enumerate(descriptions):
            if i < len(rows):
                if rows[i]["query"] != q:
                    raise ValueError("Query order changed")
                continue
            if mode=="home":
                metas,images=frames(folder,home)
                centers=predict(*model,images,q)["rc"]
                crops=[(k,*crop_image(images[k],p,Zoom_In_Tool())) for k,p in enumerate(centers) if p is not None]
                parts=[None,None]
                if crops:
                    local=predict(*model,[c[1] for c in crops],"the handle of the mug nearest the center of the image")["rc"]
                    for (k,_,bounds),pt in zip(crops,local,strict=True):
                        if pt: parts[k]=[pt[0]+bounds[1],pt[1]+bounds[0]]
                row=dict(query=q,center=centers[0],fixed=measure(metas,[np.asarray(im) for im in images],centers,parts))
            elif mode=="first":
                shot=first[i] or home
                _,images=frames(folder,shot)
                center=predict(*model,images,q)["rc"][0] if first[i] else points[i]["center"]
                row=dict(query=q,center=center,best=None,handle_rc=None,n=0,passed=0)
                if center is not None:
                    mask=handle_mask(np.asarray(images[0]),center)
                    Image.fromarray(mask).save(folder/f"handle-mask-{i}.png")
                    if mask.any():
                        row["handle_rc"]=np.median(np.argwhere(mask),axis=0).tolist()
                        row["best"],row["n"],row["passed"]=evaluate(folder,i,shot,None,center,mask)
            else:
                row={**old[i],"first_return":old[i]["best"] is not None,"object_view":first[i] is not None,"recaptured":extra[i] is not None}
                if extra[i] is not None:
                    shot=first[i] or home
                    # Source rays refer to the locked head frame. Target objects must still be stationary.
                    deltas=[float(np.linalg.norm(np.subtract(p["position_m"],extra[i]["offline_ground_truth"][m]["position_m"]))) for m,p in shot["offline_ground_truth"].items()]
                    row["max_scene_shift_m"]=max(deltas)
                    mask=np.array(Image.open(folder/f"handle-mask-{i}.png"))
                    row["best"],row["second_n"],row["second_passed"]=evaluate(folder,i,shot,extra[i],row["center"],mask)
            rows.append(row)
            save(dest,rows)
            print(layout,i,mode,'done',flush=True)
        if len(rows)!=len(descriptions): raise ValueError("Missing target")
if __name__=="__main__":
    main()
