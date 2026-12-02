import importlib.util
from pathlib import Path
import numpy as np
import pytest
spec=importlib.util.spec_from_file_location('score_cotracker_sim',Path(__file__).with_name('label_sim.py'))
score=importlib.util.module_from_spec(spec);spec.loader.exec_module(score)

@pytest.mark.parametrize('heights,expected', [([0,.03,.06],'carried'),([0,0,0],'stationary'),([0,.03,0],'dropped')])
def test_independent_physics_labels_do_not_use_tracker_predictions(monkeypatch,heights,expected):
    monkeypatch.setattr(score.kin,'tcp',lambda p:p[:3,3])
    poses=[];frames=[]
    for dz,h in zip((0,.03,.06),heights):
        p=np.eye(4);p[2,3]=dz;poses.append(p)
        frames.append(dict(positions=dict(target=[0,0,h],other=[.2,.2,0])))
    assert score.label_motion(frames,poses,'target',0)['label']==expected
