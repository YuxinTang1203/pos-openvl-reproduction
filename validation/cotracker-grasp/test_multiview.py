import importlib.util
from pathlib import Path
import numpy as np
import pytest
spec=importlib.util.spec_from_file_location('evaluate_wrist_packets',Path(__file__).with_name('evaluate_samples.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_moving_camera_keeps_one_pose_per_rgb_frame_for_both_trackers(tmp_path,monkeypatch):
    rgb=np.zeros((3,32,32,3),np.uint8);mask=np.ones((32,32),bool)
    camera=np.repeat(np.eye(4)[None],3,axis=0);camera[:,0,3]=[0,.01,.02]
    packet=tmp_path/'clip.npz'
    np.savez(packet,rgb=rgb,mask=mask,joints=np.zeros((3,6)),arm='left',top_z=.8,motion_start=1,
             K=np.array([[300,0,16],[0,300,16],[0,0,1]]),camera_pose=camera)
    seeds=np.array([[[5+i*3,10]] for i in range(5)],np.float32)
    monkeypatch.setattr(module.cv2,'goodFeaturesToTrack',lambda *a,**k:seeds)
    monkeypatch.setattr(module,'track_clip',lambda *a,**k:(np.repeat(seeds[:,0][None],3,axis=0),np.ones((3,5),bool)))
    seen=[]
    def classify(views,*args,**kwargs):
        seen.append([v.pose[0,3] for v in views])
        assert kwargs['motion_start']==1
        return dict(status='unknown')
    monkeypatch.setattr(module.lift_tracking,'point_motion',classify)
    module.evaluate(packet,'unused','cpu')
    assert seen==[[0,.01,.02],[0,.01,.02]]


def test_misaligned_camera_track_is_rejected(tmp_path):
    p=tmp_path/'clip.npz'
    np.savez(p,rgb=np.zeros((3,32,32,3),np.uint8),mask=np.ones((32,32),bool),joints=np.zeros((3,6)),
             arm='left',top_z=.8,motion_start=1,K=np.eye(3),camera_pose=np.repeat(np.eye(4)[None],2,axis=0))
    with pytest.raises(ValueError,match='Camera/frame alignment'):module.evaluate(p,'unused','cpu')
