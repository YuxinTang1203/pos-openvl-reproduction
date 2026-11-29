"""Fixed-pixel stereo probe with a cup instance constraint on handle selection."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from heldout import read,save
from multi_candidate import edge_candidates,calibrated_view,match,rough_target
from pyrualean.hosts.sam3_service import RemoteSam3
from cycle_replay import triangulate

root=Path(__file__).resolve().parent/"heldout-runs"
sam=RemoteSam3("http://127.0.0.1:47821")
def camera(d,shot,name):
    meta=shot["cameras"][name]
    return meta,np.array(Image.open(d/meta["image"]).convert("RGB"))

def cups(im):
    return [s for s in sam.segment_all(im,text_prompt="mug") if s.found]

def head_cup(im,center):
    masks=[s for s in cups(im) if s.mask[tuple(center)]]
    if masks:
        return max(masks,key=lambda s:s.score).mask
    point=sam.segment(im,point=center,min_score=0)
    return point.mask if point.found and point.mask[tuple(center)] else None

def wrist_cup(im,view,anchor):
    row,col,depth=view.project(anchor)
    if depth<=0:return None
    candidates=[]
    for s in cups(im):
        rc=np.argwhere(s.mask)
        y,x=np.median(rc,axis=0)
        ray=view.rays(y,x)
        gap=np.linalg.norm(np.cross(ray,anchor-view.pos))/np.linalg.norm(ray)
        if gap<=.075:
            candidates.append((float(np.min(np.linalg.norm(rc-[row,col],axis=1))),s.mask))
    candidates.sort(key=lambda c:c[0])
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<4):
        return None
    return candidates[0][1]

def locked_handle(im,cup):
    mask=np.zeros(im.shape[:2],np.uint8)
    if cup is None:return mask
    y,x=np.nonzero(cup)
    y0,x0=max(0,y.min()-8),max(0,x.min()-8)
    region=np.s_[y0:y.max()+9,x0:x.max()+9]
    support=cv2.dilate(cup[region].astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    acceptable=[]
    for s in sam.segment_all(im[region],text_prompt="mug handle"):
        if not s.found:continue
        inside=(s.mask & support).sum()/s.mask.sum()
        if inside>=.85 and np.any(s.mask & cup[region]):
            acceptable.append((s.score,s.mask))
    if acceptable:mask[region]=255*max(acceptable,key=lambda c:c[0])[1].astype(np.uint8)
    return mask

def measure(source,target,mask,anchor):
    metas=[source[0],target[0]]
    views=list(map(calibrated_view,metas))
    grays=[cv2.cvtColor(c[1],cv2.COLOR_RGB2GRAY) for c in (source,target)]
    pts=edge_candidates(grays[0],mask,interior=True)
    good=[]
    for rc in pts:
        r=match(rc,views,grays,metas,anchor)
        if r["xyz_m"] is not None:good.append(r)
    return max(good,key=lambda r:min(r[k]["correlation"] for k in ("forward","reverse")),default=None),len(pts)

def prepare():
    for layout in (2,3,4):
        d=root/f"layout-{layout}"
        out=d/"locked"
        out.mkdir(exist_ok=True)
        rows=[]
        for i,(shot,r) in enumerate(zip(read(d/"object-views.json"),read(d/"first.json"),strict=True)):
            h=camera(d,shot,"cam_head")
            w=camera(d,shot,"cam_right_wrist")
            center=r["center"];cup=head_cup(h[1],center)
            mask=locked_handle(h[1],cup)
            Image.fromarray(mask).save(out/f"head-handle-{i}.png")
            if cup is not None:Image.fromarray(cup).save(out/f"cup-{i}.png")
            anchor=rough_target(calibrated_view(h[0]),center)
            best,n=measure(h,w,mask,anchor)
            rc=np.median(np.argwhere(mask),axis=0).tolist() if mask.any() else center
            rows.append(dict(center=center,handle_rc=rc,first=best,n=n))
        save(out/"plan.json",rows)

if __name__=="__main__":prepare()
