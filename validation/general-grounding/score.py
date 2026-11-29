"""Frozen double-arm scoring. All reference shapes are manually marked on unlabelled RGB."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw

root=Path(__file__).resolve().parent
def load(path): return json.loads(path.read_text())
def inside(xy, polygons):
    return xy is not None and any(cv2.pointPolygonTest(np.asarray(p,np.float32),tuple(xy),False)>=0 for p in polygons)
def center(record):
    rc=record.get("centroid_rc")
    return rc[::-1] if rc else None

def score():
    labels=load(root/"reference.json")
    wrists=load(root/"wrist-reference.json")
    rows=[]
    for name,ref in labels.items():
        d=root/name
        r=load(d/"result.json"); native=load(d/"native.json")
        obj=center(native["object"])
        baseline=center(native["part"]) or obj
        answer=r["final"]
        xy=answer["xy"]
        cam=answer["camera"]
        polygons=ref["sites"] if cam=="cam_head" else [
            (np.asarray(p)*4/3).tolist() for p in wrists[name][cam]]
        aim=r["query"].get("aim_xy")
        aim_px=[aim[0]*.64,aim[1]*.48] if isinstance(aim,list) and len(aim)==2 else None
        row=dict(plan_object_xy=aim_px,plan_object_hit=inside(aim_px,[ref["object"]]),scene=name,object_query=r["query"]["object"],part_query=r["query"]["part"],
                 coarse_object_xy=obj,coarse_hit=inside(obj,[ref["object"]]),baseline_xy=baseline,
                 baseline_used_object_center=center(native["part"]) is None,baseline_hit=inside(baseline,ref["sites"]),
                 head_hit=inside(r["head"]["xy"],ref["sites"]),final_xy=xy,
                 camera=cam,switched=r["alternate"] is not None,final_hit=inside(xy,polygons))
        rows.append(row)
    keys=("plan_object_hit","coarse_hit","baseline_hit","head_hit","switched","final_hit")
    counts={k:sum(r[k] for r in rows) for k in keys}
    (root/"scores.json").write_text(json.dumps(dict(counts=counts,trials=rows),indent=2))
    print(counts)
    for row in rows:print(row)
if __name__=="__main__":score()

def panel():
    rows=load(root/"scores.json")["trials"]
    refs=load(root/"reference.json")
    wrist=load(root/"wrist-reference.json")
    sheet=Image.new("RGB",(840,3*216),"white")
    for i,r in enumerate(rows):
        scene=r["scene"]
        for j,(cam,pt,title) in enumerate([("cam_head",r["baseline_xy"],"locate"),(r["camera"],r["final_xy"],"instruction")]):
            im=Image.open(root/scene/f"home_{cam}.png").convert("RGB")
            polys=refs[scene]["sites"] if cam=="cam_head" else [(np.asarray(p)*4/3).tolist() for p in wrist[scene][cam]]
            dr=ImageDraw.Draw(im)
            for p in polys:dr.polygon([tuple(v) for v in p],outline="lime",width=1)
            if pt:
                x,y=pt;dr.line((x-5,y,x+5,y),fill="magenta"); dr.line((x,y-5,x,y+5),fill="magenta")
            support=np.asarray([v for p in polys for v in p]+([pt] if pt else []))
            if len(support):
                lo=support.min(axis=0)-20;hi=support.max(axis=0)+20
                im=im.crop((max(0,lo[0]),max(0,lo[1]),min(im.width,hi[0]),min(im.height,hi[1])))
            im.thumbnail((204,164))
            x=(i%2)*420+j*210; y=(i//2)*216
            sheet.paste(im,(x,y))
            dr=ImageDraw.Draw(sheet)
            dr.text((x,y+166),f"{scene} / {title}",fill="black")
            dr.text((x,y+184),cam+(" / no point" if pt is None else ""),fill="black")
    sheet.save(root/"comparison.png")

if __name__=="__main__": panel()
