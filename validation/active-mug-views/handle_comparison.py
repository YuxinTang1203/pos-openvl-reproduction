"""Paired view x candidate comparison on static mugs, holding head pixels fixed."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from multi_candidate import edge_candidates, match, calibrated_view, rough_target

here=Path(__file__).resolve().parent
old=here/"run-active"
new=here/"run-handle"
def load(path):
    return json.loads(path.read_text())

report=[]
canvas=Image.new("RGB",(930,810),"white")
for i,(t,prior,fresh) in enumerate(zip(load(old/"capture.json")["targets"],load(old/"results.json"),load(new/"handle-captures.json"),strict=True)):
    original=t.get("active_capture",load(old/"capture.json")["home"])
    updated=fresh["capture"]
    for mug,pose in original["offline_ground_truth"].items():
        other=updated["offline_ground_truth"][mug]
        if np.linalg.norm(np.subtract(pose["position_m"],other["position_m"]))>.001 or abs(np.dot(pose["quat_wxyz"],other["quat_wxyz"]))<.99999:
            raise RuntimeError("Target scene moved across the paired observations")
    hm=original["cameras"]["cam_head"]
    source=Image.open(old/hm["image"]).convert("RGB")
    mask=np.array(Image.open(old/f"candidate-handle-mask-{i}.png"))
    for tag,base,shot in (("previous",old,original),("handle",new,updated)):
        wm=shot["cameras"]["cam_right_wrist"]
        wrist=Image.open(base/wm["image"]).convert("RGB")
        metas=[hm,wm]
        views=list(map(calibrated_view,metas))
        grays=[cv2.cvtColor(np.array(im),cv2.COLOR_RGB2GRAY) for im in (source,wrist)]
        center=rough_target(views[0],prior["centers_rc"][0])
        for interior in [False,True]:
            pts=edge_candidates(grays[0],mask,interior=interior)
            rows=[match(p,views,grays,metas,center) for p in pts]
            good=[r for r in rows if r["xyz_m"] is not None]
            best=max(good,key=lambda r:min(r[k]["correlation"] for k in ("forward","reverse")),default=None)
            report.append(dict(index=i,view=tag,interior=interior,candidates=rows,selected=best))
            if tag=="handle" and interior:
                for j,im in enumerate((source.copy(),wrist.copy())):
                    draw=ImageDraw.Draw(im)
                    if not j:
                        for y,x in pts: draw.point((x,y),fill="cyan")
                    if best:
                        y,x=best["forward"]["rc"] if j else best["source_rc"]
                        draw.ellipse((x-5,y-5,x+5,y+5),outline="magenta",width=2)
                    canvas.paste(im.resize((333,250)),(j*350,20+270*i))
                caption=ImageDraw.Draw(canvas)
                caption.text((5,270*i),prior["query"],fill="black")
                # Magnified head patch shows where the selected point falls.
                yy,xx=np.median(np.argwhere(mask),axis=0).astype(int)
                crop=source.copy()
                if best:
                    y,x=best["source_rc"]
                    ImageDraw.Draw(crop).ellipse((x-2,y-2,x+2,y+2),outline="magenta")
                canvas.paste(crop.crop((xx-25,yy-25,xx+25,yy+25)).resize((185,185)),(710,30+270*i))
(new/"comparison.json").write_text(json.dumps(report,indent=2))
canvas.save(new/"comparison.png")
