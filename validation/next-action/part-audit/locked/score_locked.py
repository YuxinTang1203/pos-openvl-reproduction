"""Same head-frame annotation and metrics as the original part audit."""
import json
from math import dist
from statistics import mean,median
import cv2
import numpy as np
from PIL import Image, ImageDraw
from masks import ROOT,SCENES
from infer import save

labels=json.loads((ROOT/"labels.json").read_text())["handle"]
old=json.loads((ROOT/"scores-raw.json").read_text())["targets"]
rows=[]
sheet=Image.new("RGB",(720,510),"white")
for n in (2,3,4):
    scene=f"hang-{n}"
    for i,shape in enumerate(labels[str(n)]):
        r=json.loads((ROOT/"locked"/"results"/f"{scene}-{i}.json").read_text())
        xy=r["xy"]
        ref=shape["xy"]
        prev=next(a for a in old if a["scene"]==scene and a["query"]==f"mug{i}")
        boundary=cv2.pointPolygonTest(np.array(shape["outline"],np.float32),tuple(xy),True) if xy else None
        # Identity check uses the other annotated mugs' handle regions, with 2 px tolerance.
        neighbor=any(cv2.pointPolygonTest(np.array(s["outline"],np.float32),tuple(xy),True)>=-2
                     for j,s in enumerate(labels[str(n)]) if j!=i) if xy else False
        error=dist(ref,xy) if xy else None
        hit=boundary is not None and boundary>=0
        rows.append(dict(scene=scene,index=i,xy=xy,old_xy=prev["xy"],old_hit=prev["hit"],
                         hit=hit,within_two_px=boundary is not None and boundary>=-2,
                         neighbor_handle=neighbor,reference=ref,error_px=error,
                         boundary_distance_px=boundary,used_wrist=r["wrist"] is not None))
        im=Image.open(SCENES[scene]/"home_cam_head.png").convert("RGB")
        dr=ImageDraw.Draw(im)
        dr.polygon([tuple(v) for v in shape["outline"]],outline="lime")
        if xy:
            x,y=xy
            dr.line((x-3,y,x+3,y),fill="magenta");dr.line((x,y-3,x,y+3),fill="magenta")
        x,y=ref
        im=im.crop((x-40,y-24,x+40,y+24)).resize((240,144),Image.Resampling.NEAREST)
        top=(n-2)*170;left=i*240;sheet.paste(im,(left,top))
        ImageDraw.Draw(sheet).text((left+4,top+146),f"layout {n}  mug {i}: "+("hit" if hit else "miss" if xy else "no point"),fill="black")
sheet.save(ROOT/"locked"/"points.png")
errors=[r["error_px"] for r in rows if r["xy"]]
summary=dict(n=len(rows),returned=len(errors),hit=sum(r["hit"] for r in rows),within_two_px=sum(r["within_two_px"] for r in rows),
             neighbor=sum(r["neighbor_handle"] for r in rows),used_wrist=sum(r["used_wrist"] for r in rows),
             mean_px=mean(errors) if errors else None,median_px=median(errors) if errors else None,max_px=max(errors,default=None))
save(ROOT/"locked"/"scores.json",dict(summary=summary,rows=rows))
print(summary)
for r in rows: print(r["scene"],r["index"],r["hit"],r["xy"],r["error_px"],r["boundary_distance_px"],r["used_wrist"])
