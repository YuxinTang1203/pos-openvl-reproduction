"""Search the same tabletop volume in both directions, using RGB and calibration."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pyrualean.mast3r_geometry import triangulate
from pyrualean.openvl_geometry import calibrated_view
from views import rough_target


def search(views, grays, rc, center):
    src, dst = views
    ray = src.rays(*rc)
    ray2 = ray @ ray
    depth = (center-src.pos) @ ray / ray2
    distance = np.linalg.norm(src.pos + depth*ray - center)
    radius = .11  # Same target region as the preceding active-view experiment.
    if distance >= radius:
        return {"status": "outside_target"}
    half = np.sqrt((radius**2-distance**2)/ray2)
    z0, z1 = depth-half, depth+half
    ends = src.pos + np.array([[z0], [z1]])*ray
    row, col, dz = dst.project(ends)
    if z0 <= 0 or dz.min() <= 0:
        return {"status": "behind_camera"}
    length = np.linalg.norm(np.diff(np.stack([row,col]),axis=1))
    # Uniform inverse target depth gives uniform pixel sampling on the epipolar line.
    t = np.linspace(0, 1, max(2, int(np.ceil(length*2))+1))
    depths = ((1-t)*z0/dz[0]+t*z1/dz[1])/((1-t)/dz[0]+t/dz[1])
    rr, cc = np.mgrid[-5:6,-5:6] + np.asarray(rc)[:,None,None]
    def sample(gray, row, col):
        if min(row.min(),col.min())<0 or row.max()>=gray.shape[0]-1 or col.max()>=gray.shape[1]-1:
            return None
        patch=cv2.remap(gray,col.astype('f'),row.astype('f'),cv2.INTER_LINEAR).astype(float)
        if patch.std()<2:
            return None
        patch -= patch.mean()
        return patch / np.linalg.norm(patch)
    template=sample(grays[0],rr,cc)
    if template is None:
        return {"status":"unusable_source_patch"}
    rays=src.rays(rr,cc)
    candidates=[]
    for z in depths:
        r,c,dep=dst.project(src.pos+rays*z)
        patch=sample(grays[1],r,c) if dep.min()>0 else None
        if patch is not None:
            candidates.append((float(np.sum(template*patch)),np.array([r[5,5],c[5,5]])))
    if not candidates:
        return {"status":"no_candidate"}
    best,match=max(candidates,key=lambda v:v[0])
    rival=max((s for s,p in candidates if np.linalg.norm(p-match)>=3),default=-1.)
    status="accepted" if best>=.70 and best-rival>=.03 else "weak_or_ambiguous"
    return dict(status=status,rc=match.tolist(),correlation=best,lead=best-rival)


if __name__ == "__main__":
    folder=Path(__file__).resolve().parent/"run-active"
    def load(name):
        return json.loads((folder/name).read_text())
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--manual-head", action="store_true")
    manual=parser.parse_args().manual_head
    results=[]
    for trial,old,seed in zip(load("capture.json")["targets"],load("results.json"),load("feature-replay.json"),strict=True):
        shot=trial.get("active_capture",load("capture.json")["home"])
        metas=[shot["cameras"][c] for c in ("cam_head","cam_right_wrist")]
        views=list(map(calibrated_view,metas))
        images=[Image.open(folder/m["image"]).convert("RGB") for m in metas]
        grays=[cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY) for im in images]
        source=[[188,139],[232,250],[235,477]][len(results)] if manual else seed["points_rc"][0]
        center=rough_target(views[0],old["centers_rc"][0])
        f=search(views,grays,source,center)
        b=search(views[::-1],grays[::-1],f["rc"],center) if "rc" in f else {}
        cycle=float(np.linalg.norm(np.array(b["rc"])-source)) if "rc" in b else None
        row=dict(query=old["query"],source_rc=source,forward=f,reverse=b,cycle_px=cycle,xyz_m=None)
        if f["status"]=="accepted" and b.get("status")=="accepted" and cycle<=2:
            tri=triangulate(*metas,np.array([source]),np.array([f["rc"]]))
            if tri["accepted"][0]:
                row["xyz_m"]=tri["xyz_m"][0].tolist()
        results.append(row)
    (folder/("cycle-manual-head.json" if manual else "cycle-replay.json")).write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=1))
