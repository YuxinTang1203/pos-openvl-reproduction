"""Score head-image xy against frozen visible-region annotations."""
import json
from math import dist
from statistics import median, mean
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from infer import ROOT, queries, SCENES

labels = json.loads((ROOT/"labels.json").read_text())
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--raw", action="store_true")
raw_mode = parser.parse_args().raw
suffix = "-raw" if raw_mode else ""
rows = []
sheet = Image.new("RGB",(4*200,6*150),"white")
for scene, name, _ in queries():
    task, layout = scene.split("-")
    obs = json.loads((ROOT/"outputs"/f"{scene}-{name}.json").read_text())
    points = obs["normalized"]["points"]
    if raw_mode and "points" not in obs["raw"]:
        points = {k:v for k,v in obs["raw"].items() if isinstance(v,list) and len(v)==2
                  and all(type(c) in (int,float) and 0 <= c <= 1000 for c in v)}
    image = Image.open(SCENES[scene]/"home_cam_head.png").convert("RGB")
    for key in {"hang":["handle"],"pour":["mouth","rim"],"button":list(labels["buttons"])}[task]:
        canvas = image.copy()
        draw = ImageDraw.Draw(canvas)
        p = points.get(key)
        xy = [p[0]*image.width/1000,p[1]*image.height/1000] if p else None
        hole = False
        if key == "handle":
            shape = labels[key][layout][int(name[-1])]
            ref = shape["xy"]
            def within(poly):
                return xy is not None and cv2.pointPolygonTest(np.array(poly,np.float32), tuple(xy),False)>=0
            hit = within(shape["outline"])
            hole = within(shape["hole"]) if "hole" in shape else False
            draw.polygon([tuple(v) for v in shape["outline"]],outline="lime")
            if "hole" in shape:
                draw.polygon([tuple(v) for v in shape["hole"]],outline="cyan")
        else:
            x,y,rx,ry = labels[key][layout] if task == "pour" else labels["buttons"][key]
            ref = (x,y)
            hit = xy is not None and ((xy[0]-x)/rx)**2 + ((xy[1]-y)/ry)**2 <=1
            draw.ellipse((x-rx,y-ry,x+rx,y+ry),outline="lime")
        row = dict(scene=scene,query=name,key=key,reference=ref,xy=xy,hit=hit,in_handle_hole=hole,
                   error_px=dist(xy,ref) if xy else None)
        if xy:
            x,y=xy
            draw.line((x-3,y,x+3,y),fill="magenta")
            draw.line((x,y-3,x,y+3),fill="magenta")
        x,y=ref
        panel=canvas.crop((x-40,y-25,x+40,y+25)).resize((200,125),Image.Resampling.NEAREST)
        col=(len(rows)%4)*200; top=(len(rows)//4)*150
        sheet.paste(panel,(col,top))
        tag = "missing" if xy is None else "hit" if hit else "miss"
        ImageDraw.Draw(sheet).text((col+3,top+128),f"{scene} {name if task=='hang' else key} {tag}",fill="black")
        rows.append(row)
sheet.save(ROOT/f"points{suffix}.png")
summary={}
for group in ("handle","mouth","rim","button","all"):
    part=[r for r in rows if group=="all" or r["key"]==group or (group=="button" and r["scene"].startswith("button"))]
    errors=[r["error_px"] for r in part if r["xy"] is not None]
    summary[group]=dict(total=len(part),returned=len(errors),hits=sum(r["hit"] for r in part),
                       mean_px=mean(errors) if errors else None,median_px=median(errors) if errors else None,
                       max_px=max(errors,default=None))
(ROOT/f"scores{suffix}.json").write_text(json.dumps(dict(summary=summary,targets=rows),indent=2))
print(json.dumps(summary))
for r in rows:
    if not r["hit"] or r["in_handle_hole"]:
        print(r)
