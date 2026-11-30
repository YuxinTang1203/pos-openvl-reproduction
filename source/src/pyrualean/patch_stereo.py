"""Sparse calibrated patch correspondence; matching is not object-pose certification."""
import cv2
import numpy as np
from .hosts.robodojo_kinematics import TABLE_Z
from .phase_geometry import triangulate_point


def _search(first, second, pixel, *, low, high, half=3):
    src, selected, gray = first
    dst, other, image = second
    pixel = np.asarray(pixel, float)
    offsets = np.arange(-half, half+1)
    rows, cols = np.meshgrid(offsets, offsets, indexing='ij')
    rows, cols = rows+pixel[0], cols+pixel[1]
    if min(rows.min(),cols.min())<0 or rows.max()>=gray.shape[0]-1 or cols.max()>=gray.shape[1]-1:
        return None
    mapping=(cols.astype(np.float32),rows.astype(np.float32))
    if cv2.remap(selected.astype(np.uint8),*mapping,cv2.INTER_NEAREST).mean()<.85:
        return None
    template=cv2.remap(gray,*mapping,cv2.INTER_LINEAR).astype(float).ravel()
    template-=template.mean()
    if template.std()<3:
        return None
    template/=np.linalg.norm(template)
    ray=src.rays(*pixel)
    if abs(ray[2])<1e-6:
        return None
    z=np.arange(low,high+.00075,.0015)
    depths=(z-src.pos[2])/ray[2]
    depths=depths[depths>.02]
    if len(depths)<2:
        return None
    patch_rays=src.rays(rows,cols)
    normals=[np.array([0.,0.,1.]),-src.rot[:,2]]
    candidates=[]
    for normal in normals:
        denominator=patch_rays@normal
        if np.min(np.abs(denominator))<1e-5:
            continue
        scales=depths[:,None,None]*np.dot(ray,normal)/denominator
        xyz=src.pos+patch_rays[None]*scales[...,None]
        rr,cc,dep=dst.project(xyz)
        shape=rr.shape
        mr=rr.reshape(-1,shape[-1]).astype(np.float32)
        mc=cc.reshape(-1,shape[-1]).astype(np.float32)
        values=cv2.remap(image,mc,mr,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).reshape(shape)
        membership=cv2.remap(other.astype(np.uint8),mc,mr,cv2.INTER_NEAREST).reshape(shape)
        valid=(np.min(dep,axis=(1,2))>.02)&(membership.mean(axis=(1,2))>=.85)
        valid&=(rr.min(axis=(1,2))>=0)&(rr.max(axis=(1,2))<image.shape[0]-1)
        valid&=(cc.min(axis=(1,2))>=0)&(cc.max(axis=(1,2))<image.shape[1]-1)
        patches=values.reshape(len(depths),-1).astype(float)
        patches-=patches.mean(axis=1,keepdims=True)
        norms=np.linalg.norm(patches,axis=1)
        scores=patches@template/np.maximum(norms,1e-9)
        valid&=norms/np.sqrt(patches.shape[1])>=3
        for index in np.flatnonzero(valid):
            candidates.append((float(scores[index]),
                               np.array([rr[index,half,half],cc[index,half,half]])))
    if not candidates:
        return None
    score,match=max(candidates,key=lambda item:item[0])
    rival=max((s for s,p in candidates if np.linalg.norm(p-match)>=3.),default=-1.)
    # High score, a unique peak, and texture are all required.
    if score<.85 or (1-rival)/max(1-score,1e-6)<1.5:
        return None
    return match


def correspond(first, second, *, low=TABLE_Z-.005, high=TABLE_Z+.36, max_points=24):
    prepared=[]
    for view,mask,rgb in (first,second):
        prepared.append((view,np.asarray(mask,bool),cv2.cvtColor(np.asarray(rgb)[...,:3],cv2.COLOR_RGB2GRAY)))
    a,b=prepared
    interior=cv2.erode(a[1].astype(np.uint8),np.ones((3,3),np.uint8))
    corners=cv2.goodFeaturesToTrack(a[2],max_points,.02,3,mask=interior)
    diagnostics={'seeds':0 if corners is None else len(corners),'forward':0,'roundtrip':0,'accepted':0}
    results=[]
    for point in (() if corners is None else corners[:,0,::-1]):
        match=_search(a,b,point,low=low,high=high)
        if match is None:
            continue
        diagnostics['forward']+=1
        reverse=_search(b,a,match,low=low,high=high)
        if reverse is None or np.linalg.norm(reverse-point)>1.5:
            continue
        diagnostics['roundtrip']+=1
        fit=triangulate_point([a[0],b[0]],[point,match],min_ray_angle_deg=5.,
                              max_reprojection_px=1.5,max_std_m=.006)
        if fit['status']=='ok':
            results.append({**fit,'source_rc':point,'target_rc':match})
            diagnostics['accepted']+=1
    return results,diagnostics


def corroborate(first,second,pixel,other,point,normal=None,half=3):
    """A semantic descriptor match alone does not certify the same material patch."""
    def one(source,target,rc,xyz,normals):
        view,mask,rgb=source;dest,other_mask,other_rgb=target
        gray=cv2.cvtColor(np.asarray(rgb)[...,:3],cv2.COLOR_RGB2GRAY)
        image=cv2.cvtColor(np.asarray(other_rgb)[...,:3],cv2.COLOR_RGB2GRAY)
        offsets=np.arange(-half,half+1)
        rr,cc=np.meshgrid(offsets,offsets,indexing='ij')
        rr,cc=rr+rc[0],cc+rc[1]
        if rr.min()<0 or cc.min()<0 or rr.max()>=gray.shape[0]-1 or cc.max()>=gray.shape[1]-1:
            return -1.
        maps=cc.astype(np.float32),rr.astype(np.float32)
        if cv2.remap(np.asarray(mask,np.uint8),*maps,cv2.INTER_NEAREST).mean()<.8:
            return -1.
        template=cv2.remap(gray,*maps,cv2.INTER_LINEAR).astype(float)
        template-=template.mean()
        if template.std()<3:return -1.
        template/=np.linalg.norm(template)
        rays=view.rays(rr,cc);best=-1.
        for n in normals:
            denominator=rays@n
            if np.min(np.abs(denominator))<1e-6:continue
            depth=np.dot(np.asarray(xyz)-view.pos,n)/denominator
            rows,cols,forward=dest.project(view.pos+rays*depth[...,None])
            if forward.min()<=0 or rows.min()<0 or cols.min()<0 or rows.max()>=image.shape[0]-1 or cols.max()>=image.shape[1]-1:
                continue
            mapping=cols.astype(np.float32),rows.astype(np.float32)
            if cv2.remap(np.asarray(other_mask,np.uint8),*mapping,cv2.INTER_NEAREST).mean()<.8:
                continue
            values=cv2.remap(image,*mapping,cv2.INTER_LINEAR).astype(float)
            values-=values.mean()
            if values.std()<3:continue
            best=max(best,float(np.sum(template*values)/np.linalg.norm(values)))
        return best
    normals=[np.array([0.,0.,1.]),-first[0].rot[:,2],-second[0].rot[:,2]]
    if normal is not None:normals.append(np.asarray(normal))
    score=min(one(first,second,pixel,point,normals),one(second,first,other,point,normals))
    return score>=.75,score
