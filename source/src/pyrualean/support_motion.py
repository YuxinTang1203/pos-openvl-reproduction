"""Multi-view material tracking for support co-motion, using public RGB only."""
import cv2
import numpy as np


class SupportMotion:
    def __init__(self, points, samples, names, *, anchors_rc=None):
        self.points=np.asarray(points,float)
        self.frames={}
        for sample_index,((view,mask,rgb),name) in enumerate(zip(samples,names)):
            rows,cols,depth=view.project(self.points)
            if anchors_rc is not None:
                observed=np.asarray(anchors_rc[sample_index])
                finite=np.isfinite(observed).all(axis=1)
                rows=np.where(finite,observed[:,0],-1.)
                cols=np.where(finite,observed[:,1],-1.)
            rc=np.rint(np.c_[rows,cols]).astype(int)
            valid=(depth>.02)&(rc[:,0]>=0)&(rc[:,1]>=0)&(rc[:,0]<mask.shape[0])&(rc[:,1]<mask.shape[1])
            ids=np.flatnonzero(valid)
            ids=ids[mask[rc[ids,0],rc[ids,1]]]
            if len(ids)>=6:
                self.frames[name]=(cv2.cvtColor(np.asarray(rgb)[...,:3],cv2.COLOR_RGB2GRAY),
                                   np.c_[cols[ids],rows[ids]].astype(np.float32)[:,None],ids)

    def observe(self,frames):
        decisions=[]
        correspondences={}
        for name,(gray,pixels,ids) in self.frames.items():
            if name not in frames:
                continue
            view,rgb=frames[name]
            current=cv2.cvtColor(np.asarray(rgb)[...,:3],cv2.COLOR_RGB2GRAY)
            moved,found,error=cv2.calcOpticalFlowPyrLK(gray,current,pixels,None,
                                                     winSize=(21,21),maxLevel=3)
            if moved is None:continue
            back,reverse,_=cv2.calcOpticalFlowPyrLK(current,gray,moved,None,
                                                  winSize=(21,21),maxLevel=3)
            if back is None:continue
            keep=found.ravel().astype(bool)&reverse.ravel().astype(bool)&(error.ravel()<20)
            keep&=np.linalg.norm((back-pixels)[:,0],axis=1)<1.5
            r,c,d=view.project(self.points[ids])
            keep&=d>.02
            if keep.sum()<6:continue
            # Keep a contiguous optical-flow history while testing world-static points.
            self.frames[name] = (current, moved[keep].copy(), ids[keep])
            for index,pixel in zip(ids[keep], moved[:,0][keep]):
                correspondences.setdefault(int(index), []).append((view,pixel[::-1]))
            residual=np.linalg.norm(moved[:,0]-np.c_[c,r],axis=1)[keep]
            fraction=float(np.mean(residual<=3.))
            decisions.append({'camera':name,'points':int(keep.sum()),
                              'static_fraction':fraction,'median_residual_px':float(np.median(residual))})
        static=len(decisions)>=2 and all(v['static_fraction']>=.8 for v in decisions)
        moving=len(decisions)>=2 and all(v['static_fraction']<=.2 for v in decisions)
        from .phase_geometry import triangulate_point
        original, measured, sigmas = [], [], []
        for index, readings in correspondences.items():
            if len(readings)<2:continue
            fit=triangulate_point([r[0] for r in readings],[r[1] for r in readings],
                                  min_ray_angle_deg=5., max_reprojection_px=1.5,max_std_m=.006)
            if fit['status']=='ok':
                original.append(self.points[index]);measured.append(fit['xyz_m'])
                sigmas.append(max(fit['std_xyz_m']))
        motion={'status':'unknown','reason':'insufficient_current_3d_tracks'}
        if len(measured)>=6:
            try:
                from .surface_geometry import rigid_fit
                a,b=np.asarray(original),np.asarray(measured)
                rotation,translation=rigid_fit(a,b)
                residual=np.linalg.norm(a@rotation.T+translation-b,axis=1)
                if np.quantile(residual,.9)<=.006:
                    motion={'status':'measured','rotation':rotation.tolist(),
                            'translation':translation.tolist(),'sigma_m':max(.002,max(sigmas)),
                            'original_center':self.points.mean(0).tolist(),
                            'current_center':(rotation@self.points.mean(0)+translation).tolist()}
            except ValueError:
                pass
        return {'status':'static' if static else 'moving' if moving else 'unknown',
                'motion':motion,
                'views':decisions,'source':'calibrated_multiview_material_tracks'}
