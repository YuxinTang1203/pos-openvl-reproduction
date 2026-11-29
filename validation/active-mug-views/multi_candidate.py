"""Select handle edge features without access to simulation meshes or poses."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from cycle_replay import search, triangulate, calibrated_view, rough_target

folder = Path(__file__).resolve().parent / "run-active"
def read(name):
    return json.loads((folder / name).read_text())


def handle_mask(image, center):
    from pyrualean.hosts.sam3_service import RemoteSam3
    y, x = center
    region = np.s_[max(0,y-95):y+96, max(0,x-102):x+103]
    s = RemoteSam3("http://127.0.0.1:47821").segment(image[region],text_prompt="mug handle",min_score=.2)
    mask = np.zeros(image.shape[:2], np.uint8)
    if s.found:
        mask[region] = s.mask.astype(np.uint8)*255
    return mask


def edge_candidates(gray, mask, *, interior=False):
    inside = mask > 0
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    edge = inside & (distance >= 2.5 if interior else distance <= 3)
    corner = cv2.cornerMinEigenVal(gray, 5)
    # Prefer distinctive bends and junctions. Space candidates along the visible material.
    coords = np.argwhere(edge)
    ordered = sorted(coords.tolist(),key=lambda p:-corner[tuple(p)])
    chosen = []
    for p in ordered:
        if all(np.linalg.norm(np.subtract(p,q)) >= 3 for q in chosen):
            chosen.append(p)
            if len(chosen) == 12:
                break
    return chosen


def match(p, views, grays, metas, center):
    forward = search(views,grays,p,center)
    backward = search(views[::-1],grays[::-1],forward["rc"],center) if "rc" in forward else {}
    cycle = float(np.linalg.norm(np.subtract(backward["rc"],p))) if "rc" in backward else None
    record = dict(source_rc=p, forward=forward, reverse=backward, cycle_px=cycle, xyz_m=None)
    if forward["status"] == backward.get("status") == "accepted" and cycle <= 2:
        tri = triangulate(*metas,np.array([p]),np.array([forward["rc"]]))
        if tri["accepted"][0]:
            record["xyz_m"] = tri["xyz_m"][0].tolist()
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-masks", action="store_true")
    args = parser.parse_args()
    cap = read("capture.json")
    output = []
    canvas = Image.new("RGB",(720,3*200),"white")
    for i,(trial,row) in enumerate(zip(cap["targets"],read("results.json"),strict=True)):
        shot = trial.get("active_capture",cap["home"])
        metas = [shot["cameras"][c] for c in ("cam_head","cam_right_wrist")]
        views = list(map(calibrated_view,metas))
        images = [np.array(Image.open(folder/m["image"]).convert("RGB")) for m in metas]
        grays = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images]
        mask_path = folder/f"candidate-handle-mask-{i}.png"
        if args.refresh_masks or not mask_path.exists():
            Image.fromarray(handle_mask(images[0],row["centers_rc"][0])).save(mask_path)
        mask = np.asarray(Image.open(mask_path))
        pts = edge_candidates(grays[0],mask)
        center = rough_target(views[0],row["centers_rc"][0])
        candidates = [match(p,views,grays,metas,center) for p in pts]
        accepted = [r for r in candidates if r["xyz_m"] is not None]
        best = max(accepted,key=lambda r:min(r[k]["correlation"] for k in ("forward","reverse")),default=None)
        output.append(dict(query=row["query"],source_rc=best["source_rc"] if best else None,
                           xyz_m=best["xyz_m"] if best else None,passed=len(accepted),candidates=candidates))
        for j,im in enumerate(images):
            marked=Image.fromarray(im)
            draw=ImageDraw.Draw(marked)
            if j==0:
                for y,x in pts:
                    draw.point((x,y),fill="cyan")
            if best:
                y,x=best["source_rc"] if j==0 else best["forward"]["rc"]
                draw.ellipse((x-4,y-4,x+4,y+4),outline="magenta",width=1)
            y,x=row["centers_rc"][j]
            patch=marked.crop((x-70,y-65,x+70,y+65)).resize((200,185))
            canvas.paste(patch,(j*355+10,i*200+15))
        ImageDraw.Draw(canvas).text((8,i*200),row["query"],fill="black")
    (folder/"cycle-multi.json").write_text(json.dumps(output,indent=2))
    canvas.save(folder/"cycle-multi.png")
