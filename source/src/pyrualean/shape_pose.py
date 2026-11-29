"""Offline RGB silhouette pose fitting with a fixed object-local shape.

The shape is an explicit conditional prior, never an old world height. No task,
plane, robot controller or simulator truth enters this estimator. Convex shapes
only: unmodelled concavities/shape errors invalidate the interpretation.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .relation_perception import _seed


def fit_shape_pose(observations, vertices, *, max_nfev=70, shape_resolution_m=.002,
                   initial_pose=None):
    vertices=np.asarray(vertices,float)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<4 or not np.isfinite(vertices).all():
        raise ValueError('Supply finite object-local shape vertices')
    if not observations:return {'status':'unknown','reason':'no_current_mask','bounds_m':None}
    prepared=[]
    for view,mask,hidden in observations:
        mask=np.asarray(mask,bool);hidden=np.asarray(hidden,bool)
        if mask.sum()<16:continue
        inside=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
        outside=cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5)
        prepared.append((view,mask,hidden,outside-inside))
    if not prepared:return {'status':'unknown','reason':'no_current_mask','bounds_m':None}
    seed=_seed([(v,m,h) for v,m,h,_ in prepared])
    v,m,_,_=prepared[0];rr,cc=np.nonzero(m);ray=v.rays(np.median(rr),np.median(cc));ray/=np.linalg.norm(ray)
    extent=np.ptp(vertices,axis=0).max()
    distance=extent*min(v.fx,v.fy)/max(np.ptp(rr),np.ptp(cc),1)
    centres=[seed] if seed is not None else [v.pos+ray*distance]
    def project(p,view):
        world=vertices@Rotation.from_rotvec(p[3:]).as_matrix().T+p[:3]
        r,c,d=view.project(world)
        xy=np.column_stack((c,r)).astype('float32')
        hull=cv2.convexHull(xy).reshape(-1,2)
        # Fixed number of samples by contour arc length, independent of hull topology.
        end=np.roll(hull,-1,axis=0);length=np.linalg.norm(end-hull,axis=1)
        cumulative=np.r_[0,np.cumsum(length)];t=np.linspace(0,cumulative[-1],96,endpoint=False)
        edge=np.clip(np.searchsorted(cumulative,t,side='right')-1,0,len(hull)-1)
        sample=hull[edge]+((t-cumulative[edge])/np.maximum(length[edge],1e-8))[:,None]*(end-hull)[edge]
        return world,hull,sample,d
    def residual(p):
        errors=[]
        for view,mask,hidden,sdf in prepared:
            _,_,xy,d=project(p,view)
            coords=(xy[:,0].astype('float32')[None],xy[:,1].astype('float32')[None])
            values=cv2.remap(sdf,*coords,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=100).ravel()
            occluded=cv2.remap(hidden.astype('uint8'),*coords,cv2.INTER_NEAREST).ravel()>0
            values[occluded]=0
            if np.any(d<=.02):values[:]=100
            errors.extend(values)
        return np.asarray(errors)
    def jacobian(p):
        steps=np.array([.0001]*3+[.002]*3)
        return np.column_stack([(residual(p+np.eye(6)[i]*step)-
                                 residual(p-np.eye(6)[i]*step))/(2*step)
                                for i,step in enumerate(steps)])
    candidates=[]
    starts=[np.r_[centre,[0,0,yaw]] for centre in centres for yaw in (0,np.pi/4)]
    if initial_pose is not None:
        previous=np.asarray(initial_pose,float)
        if previous.shape!=(6,) or not np.isfinite(previous).all():
            raise ValueError('initial_pose must contain six finite values')
        starts.insert(0,previous)
    for start in starts:
            # Finite differences must exceed image resampling quantization.
            opt=least_squares(residual,start,jac=jacobian,max_nfev=max_nfev,loss='soft_l1',f_scale=2)
            qualities=[];world=None
            for view,mask,hidden,_ in prepared:
                world,hull,_,depth=project(opt.x,view)
                rendered=np.zeros(mask.shape,'uint8')
                cv2.fillConvexPoly(rendered,np.rint(hull).astype('int32'),1)
                visible=~hidden;pred=rendered.astype(bool)&visible;truth=mask&visible
                iou=(pred&truth).sum()/max(1,(pred|truth).sum())
                if np.any(depth<=.02):iou=0.
                fraction=pred.sum()/max(1,rendered.sum())
                qualities.append({'iou':float(iou),'visible_fraction':float(fraction)})
            score=min(q['iou'] for q in qualities)
            candidates.append((score,opt.x,world,qualities))
    score,pose,world,quality=max(candidates,key=lambda x:x[0])
    # Occlusion in one camera must not veto a second camera's visible evidence.
    # All included views must still match; the pose prior is only an optimizer
    # initialization and never substitutes for a current-image fit.
    if score<.60 or max(q['visible_fraction'] for q in quality)<.3:
        return {'status':'unknown','reason':'shape_or_pose_not_explained','bounds_m':None,'view_fit':quality}
    return {'status':'measured','bounds_m':[world.min(axis=0).tolist(),world.max(axis=0).tolist()],
            'vertices_xyz_m':world.tolist(),
            'center_xyz_m':pose[:3].tolist(),'rotation_vector':pose[3:].tolist(),
            'boundary_error_m':shape_resolution_m,'view_fit':quality,'method':'object_local_shape_current_pose',
            'execution_ready':False,'uncertainty_calibrated':False,
            'limitations':['Conditional on independently validated rigid convex shape and instance identity.',
                           'Reprojection fit is not physical support proof; single-view shape poses can be ambiguous.',
                           'Shape resolution is a discretization floor, not calibrated pose uncertainty. Do not drive execution.']}
