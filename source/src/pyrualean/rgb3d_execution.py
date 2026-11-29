"""Calibrated RGB localization and opt-in tracked close approaches."""
from collections import deque
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools
from .multiview_lift import CAMERAS, MODELS, ROOT


class RGBGeometry:
    def __init__(self, guard, closed_loop):
        self.guard = guard
        self.closed_loop = closed_loop
        self.frames = {}
        self.anchors = deque(maxlen=8)

    def cloud(self, obs, camera):
        key = tools._scene(self.guard.primitives, obs)["key"]
        if self.frames.get("key") != key:
            self.frames = {"key": key}
        if camera in self.frames:
            return self.frames[camera]
        self.frames[camera] = None
        order = [CAMERAS.index(camera), *[i for i, name in enumerate(CAMERAS) if name != camera]]
        state = tools._shown(obs)
        try:
            with tempfile.TemporaryDirectory(prefix="rgb3d-observation-") as tmp:
                packet, output = Path(tmp)/"input.npz", Path(tmp)/"cloud.npz"
                np.savez(packet, rgb=np.stack([obs["vision"][name]["color"] for name in CAMERAS]),
                         order=order, **{arm:tools._joints(state,arm) for arm in kin.ARMS})
                env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str,(
                    ROOT/"source/src", MODELS/"deps", MODELS/"map-anything-main"))))
                env.pop("PYTHONHOME",None)
                run = subprocess.run([str(ROOT/".venv/bin/python"),"-m","pyrualean.metric_surface",
                                      str(packet),str(output),str(MODELS),"--cloud"],
                                     env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=70)
                if run.returncode:
                    raise RuntimeError(run.stderr.decode(errors="replace")[-400:])
                with np.load(output) as cloud:
                    self.frames[camera] = cloud["pc"],cloud["rc"],cloud["c2w"]
        except (OSError,RuntimeError,ValueError,KeyError,subprocess.TimeoutExpired) as exc:
            self.guard.phases.event("rgb3d_inference_unavailable", camera=camera, reason=str(exc))
        return self.frames[camera]

    def points(self, obs, camera, mask):
        from .metric_surface import estimate_scale
        cloud = self.cloud(obs,camera)
        if cloud is None:
            return None
        pc,rc,c2w = cloud
        selected = mask[rc[:,0],rc[:,1]]
        scale = estimate_scale(pc,selected,c2w)
        if scale is None or not .75 <= scale <= 1.25:
            return None
        points = pc[selected] @ c2w[:3,:3].T * scale + c2w[:3,3]
        return points, rc[selected]

    def register(self, obs, camera, mask, point, height):
        if not self.closed_loop or camera != "cam_head":
            return
        image = gray(obs)
        view = sight.head_view()
        rr, cc, _ = view.project([*point[:2],height])
        y,x = np.indices(mask.shape)
        local = mask & (((y-rr)**2+(x-cc)**2)<55**2)
        features = cv2.goodFeaturesToTrack(image, maxCorners=32, qualityLevel=.01, minDistance=4,
                                            mask=local.astype(np.uint8))
        if features is not None and len(features)>=4:
            self.anchors.appendleft((np.asarray(point),float(height),image,features,
                                     self.guard.robo.state().step))

    def localize(self, obs, camera, mask, original):
        current = original.get("center_xyz")
        height = original.get("top_z")
        if current is not None and height is not None:
            self.register(obs,camera,mask,current,height)
        if original.get("views",0)>=2 and not original.get("height_guess"):
            return original
        cloud = self.points(obs,camera,mask)
        geometry = None if cloud is None else tools.object_geometry(cloud[0])
        if geometry is None:
            return original
        candidate = geometry["center_xyz"]
        if current is not None and np.linalg.norm(np.subtract(candidate,current))>.022:
            return original
        if not kin.TABLE_Z+.006<=geometry["top_z"]<=kin.TABLE_Z+.25:
            return original
        if current is not None:
            geometry["center_xyz"] = [*current[:2],candidate[2]]
        actual = geometry["center_xyz"]
        self.register(obs,camera,mask,actual,geometry["top_z"])
        self.guard.phases.event("rgb3d_locate_applied",camera=camera,xyz=actual,top_z=geometry["top_z"])
        fields = ("center_xyz","top_z","height_m")
        if current is None:
            fields = tuple(geometry)
            original = {k:v for k,v in original.items() if k!="geometry_error"}
        return {**original,**{k:geometry[k] for k in fields}, "geometry_source":"MapAnything"}

    def project(self, obs, camera, mask, rc, original):
        current = original.get("world_xyz")
        if original.get("surface")=="object" and current is not None:
            self.register(obs,camera,mask,current,current[2])
        if original.get("views",0)>=2 and not original.get("height_guess"):
            return original
        cloud = self.points(obs,camera,mask)
        if cloud is None:
            return original
        xyz,pixels = cloud
        neighbors = np.linalg.norm(pixels-rc,axis=1)<=4
        if neighbors.sum()<5 or np.ptp(xyz[neighbors,2])>.014:
            return original
        point = np.median(xyz[neighbors],axis=0)
        if not kin.TABLE_Z+.006<=point[2]<=kin.TABLE_Z+.25:
            return original
        if current is not None and original.get("surface")=="object" and np.linalg.norm(point-current)>.022:
            return original
        view = tools._view(camera,tools._shown(obs))
        xy,valid = view.on_plane(np.array([rc[0]]),np.array([rc[1]]),point[2])
        if not valid[0]:
            return original
        point = np.r_[xy[0],point[2]]
        self.register(obs,camera,mask,point,point[2])
        self.guard.phases.event("rgb3d_projection_applied",camera=camera,pixel=list(map(int,rc)),xyz=point.tolist())
        return {**original,"world_xyz":point.tolist(),"surface":"object",
                "depth_m":float(-((point-view.pos)@view.rot)[2]),"geometry_source":"MapAnything"}

    def approach(self, move, xyz, params):
        """Track the selected region through a vertical approach and correct before contact."""
        arm = params["arm"]
        state = self.guard.robo.state()
        start = np.asarray(state.arm(arm).tcp_pos)
        goal = np.asarray(xyz,dtype=float)
        if state.truncated or not self.closed_loop or start[2]-goal[2]<.035 or goal[2]>kin.TABLE_Z+.12:
            return move(xyz,**params)
        anchor = min((a for a in self.anchors if state.step-a[-1]<=8),
                     key=lambda a:np.linalg.norm(a[0][:2]-goal[:2]), default=None)
        if anchor is None or np.linalg.norm(anchor[0][:2]-goal[:2])>.025:
            return move(xyz,**params)
        _,height,source,features,_ = anchor
        hover = goal.copy()
        hover[2] = max(goal[2]+.025,height+.028)
        if hover[2]>=start[2]-.010:
            return move(xyz,**params)
        # Delay a requested closure until the original final segment.
        hover_move = move(hover.tolist(),**{**params,"gripper":0})
        if hover_move.ik_error or not hover_move.reached or hover_move.truncated:
            return hover_move
        frame = gray(tools._obs(self.guard.primitives))
        shift = tracked_shift(source,frame,features,height)
        corrected = goal.copy()
        applied = shift is not None and .0015<np.linalg.norm(shift)<=.015
        if applied:
            corrected[:2] += shift
        self.guard.phases.event("rgb3d_tracked_approach",arm=arm,requested=goal.tolist(),
                                corrected=corrected.tolist(),supported=shift is not None,applied=bool(applied))
        result = move(corrected.tolist(),**params)
        return replace(result,start_xyz=hover_move.start_xyz,steps_used=hover_move.steps_used+result.steps_used)


def gray(obs):
    return cv2.cvtColor(obs["vision"]["cam_head"]["color"],cv2.COLOR_RGB2GRAY)


def tracked_shift(before, after, seed, height):
    newer, ok, _ = cv2.calcOpticalFlowPyrLK(before,after,seed,None)
    if newer is None:
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(after,before,newer,None)
    if back is None:
        return None
    a,b = seed[:,0],newer[:,0]
    keep = ok[:,0].astype(bool)&reverse[:,0].astype(bool)&(np.linalg.norm(back[:,0]-a,axis=1)<1)
    if keep.sum()<4:
        return None
    a,b = a[keep],b[keep]
    shift = b-a
    agree = np.linalg.norm(shift-np.median(shift,axis=0),axis=1)<1.5
    if agree.sum()<4 or agree.mean()<.6:
        return None
    view = sight.head_view()
    x1,valid1 = view.on_plane(a[agree,1],a[agree,0],height)
    x2,valid2 = view.on_plane(b[agree,1],b[agree,0],height)
    valid=valid1&valid2
    return np.median(x2[valid]-x1[valid],axis=0) if valid.sum()>=4 else None
