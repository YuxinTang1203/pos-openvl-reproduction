import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('audit', Path(__file__).with_name('audit_regrasp.py'))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def fixture(final_z=.870, release=True, support_shift=0):
    frames = [dict(step=i, positions={'block_2': [0., 0., z], 'block_0': [0., 0., .780]})
              for i, z in enumerate([.810, .810, .810, .810, .810, .838, final_z])]
    frames[-1]['positions']['block_0'][0] += support_shift
    grips = [1, -1 if release else 1, 0, 0, 1, 0]
    calls = [dict(stateful=True, env_steps=1, tool='move_pose', kwargs=dict(arm='left', gripper=g)) for g in grips]
    return frames, calls


def test_ascent_frame_in_old_placement_window_does_not_shrink_measured_lift():
    score = audit.evaluate(*fixture(), tcp=lambda f, a: [0, 0, .92])
    assert score['completed']
    assert abs(score['cycles'][0]['lift_mm']-60) < 1e-8


def test_no_release_or_no_withdrawal_or_insufficient_lift_or_moving_support_fails():
    for args, hand in [({'release': False}, .92), ({}, .82), ({'final_z': .85}, .92), ({'support_shift': .01}, .92)]:
        assert not audit.evaluate(*fixture(**args), tcp=lambda f, a: [0, 0, hand])['completed']
