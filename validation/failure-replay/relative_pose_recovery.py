"""Bounded relative-pose control using a frozen RGB pointmap and live calibrated tracks."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.multiview_lift import views


def pixel(value, shape):
    xy = np.asarray(value,float)
    if xy.shape!=(2,) or not np.isfinite(xy).all() or np.any((xy<0)|(xy>1000)):
        raise ValueError("missing landmark")
    return xy * (np.asarray(shape[:2])[::-1]-1) / 1000


def landmark(q, pixels, world):
    distance, index = cKDTree(pixels).query(q,k=min(5,len(pixels)))
    if np.asarray(distance).min()>6:
        raise ValueError("landmark has no observed 3D surface")
    return np.median(world[np.asarray(index)[np.asarray(distance)<=8]],axis=0)


class RigidImageTrack:
    def __init__(self,rgb,mask,rc,world,v):
        self.k = np.array([[v.fx,0,v.cx],[0,v.fy,v.cy],[0,0,1.]])
        self.gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        xy = rc[:,::-1]
        support=np.zeros(mask.shape,np.uint8)
        support[rc[:,0],rc[:,1]]=1
        supported_mask=(cv2.dilate(support,np.ones((3,3),np.uint8))!=0)&mask
        corners = cv2.goodFeaturesToTrack(self.gray,80,.004,2,mask=supported_mask.astype("uint8"))
        if corners is None:
            raise ValueError("surface has no trackable texture")
        corners = corners[:,0]
        distances, indices = cKDTree(xy).query(corners)
        keep = distances<=2.5
        if keep.sum()<6:
            raise ValueError("fewer than six RGB keypoints have 3D support")
        self.xyz = world[indices[keep]]
        r,c,_ = v.project(self.xyz)
        self.initial = np.c_[c,r].astype("float32").reshape(-1,1,2)
        self.pixel = self.initial.copy()
        self.live = np.ones(len(self.xyz),bool)

    def update(self,rgb,v):
        image = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        p,f,_ = cv2.calcOpticalFlowPyrLK(self.gray,image,self.pixel,None)
        if p is None:
            raise ValueError("tracking lost")
        back,b,_ = cv2.calcOpticalFlowPyrLK(image,self.gray,p,None)
        if back is None:
            raise ValueError("reverse tracking lost")
        self.live &= f[:,0].astype(bool)&b[:,0].astype(bool)&(np.linalg.norm((back-self.pixel)[:,0],axis=1)<1.2)
        self.gray,self.pixel = image,p
        if self.live.sum()<6:
            raise ValueError("not enough visible points for rigid pose")
        world_to_camera = np.diag([1,-1,-1])@v.rot.T
        rvec = cv2.Rodrigues(world_to_camera)[0]
        tvec = (-world_to_camera@v.pos).reshape(3,1)
        ok,rvec,tvec,inliers = cv2.solvePnPRansac(
            self.xyz[self.live].copy(),p[self.live].copy(),self.k,None,rvec,tvec,
            useExtrinsicGuess=True,reprojectionError=2.0,iterationsCount=80,
            flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inliers is None or len(inliers)<6 or len(inliers)<.6*self.live.sum():
            raise ValueError("rigid pose has insufficient reprojection support")
        rotation = world_to_camera.T@cv2.Rodrigues(rvec)[0]
        offset = world_to_camera.T@tvec.ravel()+v.pos
        return rotation,offset,int(len(inliers))


def solve(motion,params,observe,indices,held,receiver,source,destination,axes, max_updates=6):
    """Observe both rigid bodies after each correction; only proceed once both are aligned."""
    arm = params["arm"]
    actions,estimates=[],[]
    for _ in range(max_updates):
        packet = observe()
        cameras = views({a:packet[a] for a in kin.ARMS})
        h,d=indices
        try:
            sr,st,si = held.update(packet["rgb"][h],cameras[h])
            dr,dt,di = receiver.update(packet["rgb"][d],cameras[d])
        except (cv2.error,ValueError) as exc:
            estimates.append({"reason":str(exc)})
            break
        goal, attached = dr@destination+dt, sr@source+st
        delta = goal-attached
        adjustment = np.zeros(3)
        if axes is not None:
            a,b = sr@axes[0],dr@axes[1]
            cross = np.cross(a,b)
            angle = np.arctan2(np.linalg.norm(cross),np.clip(a@b,-1,1))
            if np.linalg.norm(cross)>1e-6:
                adjustment = cross/np.linalg.norm(cross)*angle
        angle_deg = float(np.degrees(angle)) if axes is not None else None
        estimates.append(dict(relative_rotation=(dr.T@sr).tolist(),relative_translation=(dr.T@(attached-goal)).tolist(),
                              contact_delta_m=delta.tolist(),axis_error_deg=angle_deg,inliers=[si,di]))
        if np.linalg.norm(delta[:2])<.004 and abs(delta[2])<.005 and (angle_deg is None or angle_deg<8):
            return True,actions,estimates
        if np.linalg.norm(delta)>.10 or (angle_deg is not None and angle_deg>50):
            break
        state = motion.bridge.get_obs()["state"]
        q = motion.tools._joints(state,arm)
        pose = kin.fk(arm,q)
        tcp = kin.tcp(pose)
        norm = np.linalg.norm(adjustment)
        applied = adjustment*min(1,np.deg2rad(10)/max(norm,1e-9))
        turn = Rotation.from_rotvec(applied).as_matrix()
        goal_xyz = tcp+np.clip(delta,-.018,.018) - (turn-np.eye(3))@(attached-tcp)
        pitch,yaw,roll = kin.angles(turn@pose[:3,:3])
        action = motion.execute("move_pose",dict(arm=arm,xyz=goal_xyz.tolist(),pitch=pitch,yaw=yaw,
                                                roll=roll,gripper=1,path="line"))
        actions.append(action)
        if action["result"].get("ik_error") or not action["steps"]:
            break
    return False,actions,estimates


def bind_role(image,sam,query,seed,held):
    height,width=image.shape[:2]
    def collect(items):
        return [np.asarray(c.mask,bool) for c in items if c.mask is not None
                and 30<=np.count_nonzero(c.mask)<height*width*.20]

    def distance(mask):
        return np.min(np.linalg.norm(np.argwhere(mask)-seed,axis=1))

    candidates=collect(sam.segment_all(image,text_prompt=query,min_score=.15))
    if held and (not candidates or min(map(distance,candidates))>10):
        for delta in ((0,0),(5,0),(8,-7),(8,7),(-5,-6)):
            r,c=np.rint(np.array(seed)+delta).astype(int)
            if 0<=r<height and 0<=c<width:
                result=sam.segment(image,point=[int(r),int(c)],min_score=.15)
                if result.found and result.mask.sum()<=.004*height*width:
                    candidates.extend(collect([result]))
    if not candidates:
        raise ValueError(f"no mask for {query}")
    return min(candidates,key=lambda m: np.linalg.norm(np.argwhere(m).mean(axis=0)-seed)+.15*np.sqrt(m.sum()))


def initialize_mate(images,masks,roles,data,cameras):
    from pyrualean.metric_surface import estimate_scale
    surf=[]
    for mask,cloud in zip(masks,data):
        rc,pc,c2w=cloud["rc"],cloud["pc"],cloud["c2w"]
        selected=mask[rc[:,0],rc[:,1]]
        scale=estimate_scale(pc,selected,c2w)
        if scale is None:
            raise ValueError("scene scale unavailable")
        surf.append((rc[selected], pc[selected]@c2w[:3,:3].T*scale+c2w[:3,3]))
    def point(raw,i):
        yx,xyz=surf[i]
        return landmark(pixel(raw,images[i].shape),yx[:,::-1],xyz)
    sites=[point(roles.get(k),i) for i,k in enumerate(("source","destination"))]
    axes=None
    axis_keys=("source_axis","destination_axis")
    if all(roles.get(k) is not None for k in axis_keys):
        raw=[np.asarray(roles[k],dtype=float) for k in axis_keys]
        if all(x.size==4 and np.isfinite(x).all() for x in raw):
            vec=[]
            for i,points in enumerate(raw):
                try:
                    first,last=[point(rc,i) for rc in points.reshape(2,2)]
                except ValueError:
                    break
                length=np.linalg.norm(last-first)
                if length<.008:
                    break
                vec.append((last-first)/length)
            if len(vec)==2:
                axes=vec
    tracks=[RigidImageTrack(im,m,*s,v) for im,m,s,v in zip(images,masks,surf,cameras)]
    return tracks,sites,axes
