import numpy as np
from audit_grasp_postclosure import audit


def frame(step, tcp, target, other=(1., 1., 0.)):
    return dict(step=step, tcp=np.array(tcp), positions=dict(target=target, other=other))


def fixture():
    calls = [dict(tool='grip', kwargs=dict(arm='left', gripper=1), env_steps=5),
             dict(tool='move_pose', kwargs=dict(arm='left', gripper=0), env_steps=4)]
    # Closing rotates the object 6 cm around the fingers; after closure it is stable.
    frames = {0:frame(0, (0,0,0), (.06,0,0)),
              5:frame(5, (0,0,0), (0,0,0)),
              9:frame(9, (0,0,.06), (0,0,.06)),
              10:frame(10, (0,0,.06), (0,0,.06))}
    return calls, frames


def score(calls, frames):
    return audit(calls, frames, 'target', lambda f,a:(f['tcp'], np.eye(3)))


def test_closure_settling_is_not_lift_slip():
    result = score(*fixture())
    assert result['lift_success'] and result['sustained_success']
    assert result['postclose_step'] == 5
    assert result['max_postlift_rigid_drift_mm'] == 0


def test_slip_during_lift_fails():
    calls, frames = fixture()
    frames[9]['positions']['target'] = (.04,0,.06)
    assert not score(calls, frames)['lift_success']


def test_later_drop_keeps_lift_but_fails_retention():
    calls, frames = fixture()
    frames[10]['positions']['target'] = (0,0,0)
    result = score(calls, frames)
    assert result['lift_success'] and not result['sustained_success']


def test_no_close_cannot_pass():
    calls, frames = fixture()
    assert not score(calls[1:], frames)['lift_success']


def test_wrong_object_cannot_pass():
    calls, frames = fixture()
    for f in frames.values():
        f['positions']['target'], f['positions']['other'] = f['positions']['other'], f['positions']['target']
    assert score(calls, frames)['carried'] == ['other']
    assert not score(calls, frames)['lift_success']


def test_release_is_not_sustained_to_end():
    calls, frames = fixture()
    calls.append(dict(tool='grip', kwargs=dict(arm='left', gripper=-1), env_steps=1))
    result = score(calls, frames)
    assert result['retained_during_held_interval'] and not result['sustained_success']
