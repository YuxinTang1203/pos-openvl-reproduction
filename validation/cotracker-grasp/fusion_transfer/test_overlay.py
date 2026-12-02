"""Run against the prepared overlay and archived native backend."""
from types import SimpleNamespace

import numpy as np
import pytest


dino = pytest.importorskip('pyrualean.fusion_dino_reseed')
tracking = pytest.importorskip('pyrualean.fusion_tracking_observer')
tools = tracking.tools


def test_observer_preserves_native_result_and_reports_after_cell(tmp_path, monkeypatch):
    toolkit = SimpleNamespace(_primitives=SimpleNamespace(_last_obs={}))
    native_response = {'log': {'result': {'reached': False}}, 'step': 2}
    calls = []

    def original(name, args):
        calls.append((name, args))
        return native_response

    def original_after(name, result, records):
        assert name == 'python'
        assert result.result['grasp_motion_evidence']['reports'][0]['status'] == 'unknown'
        return result

    for name in ('_act', '_locate_mask_result'):
        # Undo the observer's module hooks after this test.
        monkeypatch.setattr(tools, name, getattr(tools, name))
    toolkit.execute_tool = original
    kit = SimpleNamespace(robo=SimpleNamespace(_backend=SimpleNamespace(toolkit=toolkit)),
                          workspace=tmp_path / 'workspace')
    harness = SimpleNamespace(after_tool=original_after)
    tracking.install(kit, harness)
    args = {'arm': 'left', 'gripper': 1, 'xyz': [0.2, 0.0, 0.8]}
    assert toolkit.execute_tool('move_pose', args) is native_response
    assert calls == [('move_pose', args)]
    observer = toolkit._primitives.fusion_tracking_observer
    observer.reports.append({'status': 'unknown'})
    result = SimpleNamespace(result={'output': 'original output'})
    assert harness.after_tool('python', result, []) is result
    assert result.result['output'] == 'original output'
    assert not observer.reports


def test_dinov2_reseed_rejects_equally_supported_rival():
    source = np.eye(5)
    expected = np.c_[np.arange(5) * 20, np.zeros(5)]
    points, report = dino.match(source, source, expected, expected + [1., 2.])
    assert report['seed_points'] == 5
    np.testing.assert_allclose(points[:, 0], expected + [1., 2.])
    competing = np.concatenate((source, source))
    current = np.concatenate((expected, expected + [0., 20.]))
    points, report = dino.match(source, competing, expected, current)
    assert points is None and report['matches'] == 0
