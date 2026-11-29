"""Score frozen outputs after both branches have finished."""
from math import dist
from statistics import median
import cv2
import numpy as np
from PIL import Image,ImageDraw
from verify_handles import out,read,ROOT,SCENES,save

labels=read(ROOT/"labels.json")["handle"]
baseline=read(ROOT/"locked"/"scores.json")["rows"]
rows=[]
panel=Image.new("RGB",(720,510),"white")
for previous in baseline:
    scene,i=previous["scene"],previous["index"]
    result=read(out/f"{scene}-{i}.json")
    assert previous["xy"]==result["original"]
    n=int(scene.split("-")[1])
    shape=labels[str(n)][i]
    poly=np.asarray(shape["outline"],np.float32)
    xy=result["xy"]
    hit=xy is not None and cv2.pointPolygonTest(poly,tuple(xy),False)>=0
    w=result["wrist"]
    row=dict(scene=scene,index=i,previous_hit=previous["hit"],hit=hit,xy=xy,
             error_px=dist(shape["xy"],xy) if xy else None,wrist=w is not None,
             status=w["status"] if w else "accepted_head",head_region_px=result["head_region_px"])
    rows.append(row)
    im=Image.open(SCENES[scene]/"home_cam_head.png").convert("RGB")
    dr=ImageDraw.Draw(im)
    dr.polygon([tuple(p) for p in shape["outline"]],outline="lime")
    for pt,color in ((previous["xy"],"orange"),(xy,"magenta")):
        if pt:
            x,y=pt;dr.line((x-3,y,x+3,y),fill=color);dr.line((x,y-3,x,y+3),fill=color)
    x,y=shape["xy"]; left=i*240; top=(n-2)*170
    panel.paste(im.crop((x-40,y-24,x+40,y+24)).resize((240,144),Image.Resampling.NEAREST),(left,top))
    ImageDraw.Draw(panel).text((left+3,top+146),f"{scene}/{i} {row['status']}",fill="black")
summary=dict(hits=sum(r["hit"] for r in rows),returned=sum(r["xy"] is not None for r in rows),
             kept=sum(r["hit"] and r["previous_hit"] for r in rows),
             corrected=sum(r["hit"] and not r["previous_hit"] for r in rows),
             wrist_views=sum(r["wrist"] for r in rows))
errs=[r["error_px"] for r in rows if r["xy"]]
summary["median_px"]=median(errs) if errs else None
save(out/"scores.json",dict(summary=summary,rows=rows))
panel.save(out/"comparison.png")
print(summary)
for r in rows: print(r["scene"],r["index"],r["status"],r["hit"],r["head_region_px"])
