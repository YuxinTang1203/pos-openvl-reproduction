import importlib.util
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).parent))
spec = importlib.util.spec_from_file_location('compare_versions', Path(__file__).with_name('compare_versions.py'))
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def test_matched_intervention_cannot_change_planner_or_budget():
    baseline = {'pos': {'refresh_interval': 2}, 'part_dinov2_device': 'cuda'}
    overrides = {'simple': {'correspondence_backend':'roma', 'temporal_tracking':True}}
    assert compare.perception_override(baseline,'prior',overrides) == baseline
    assert compare.perception_override(baseline,'simple',overrides)['pos'] == baseline['pos']
    with pytest.raises(ValueError):
        compare.perception_override(baseline,'simple',{'simple':{'pos':{'refresh_interval':1}}})


def test_zero_motion_timeout_is_valid_but_not_success(monkeypatch, tmp_path):
    monkeypatch.setattr(compare.paired, 'summarize_trial', lambda _: dict(status='timeout', completed=False))
    score = compare.score_episode(tmp_path, 'alignment0')
    assert score['valid_episode'] and score['truth_frames'] == 0
    assert not score['completed'] and not score['correctly_confirmed_and_stopped']


def test_gpu_failure_is_not_scored_as_a_valid_zero_measurement_comparison(monkeypatch,tmp_path):
    monkeypatch.setattr(compare.paired,'summarize_trial',lambda _:dict(status='timeout',completed=True))
    path=tmp_path/'observation_phases/events.jsonl';path.parent.mkdir()
    path.write_text(json.dumps(dict(type='interaction_loop',report=dict(features=dict(
        status='unknown',reason='observer_unavailable',detail='CUDA out of memory.'))))+'\n')
    score=compare.score_episode(tmp_path,'wood')
    assert score['valid_episode'] and score['completed']
    assert not score['valid_perception_comparison']
    assert score['perception_resource_failures']==['CUDA out of memory.']


def test_native_harness_event_key_counts_continuous_observations(monkeypatch,tmp_path):
    monkeypatch.setattr(compare.paired,'summarize_trial',lambda _:dict(status='timeout',completed=False))
    path=tmp_path/'general_harness/events.jsonl';path.parent.mkdir()
    path.write_text(json.dumps(dict(event='continuous_perception',status='observed',visible_points=7,
        geometry=dict(status='ok')))+'\n')
    score=compare.score_episode(tmp_path,'wood')
    assert score['continuous_observation']['pose_updates']==1
    assert score['continuous_observation']['visible_point_observations']==7


def test_partial_geometry_is_not_a_complete_functional_part(monkeypatch, tmp_path):
    monkeypatch.setattr(compare.paired, 'summarize_trial', lambda _: dict(status='timeout', completed=False))
    packet = dict(status='observed', step=1, evidence_id='rgb1', source=dict(status='ok',
        xyz_m=[0, 0, .1], kind='axis', geometry_kind='point', actionable=True))
    event = dict(type='paired_measurement', reference='object1', native_step=1, packet=packet)
    path = tmp_path/'observation_phases/events.jsonl'
    path.parent.mkdir()
    path.write_text('\n'.join(json.dumps(event) for _ in range(2))+'\n')
    score = compare.score_episode(tmp_path, 'alignment0')
    assert score['observation_packets'] == 1 and score['visible_points'] == 1
    assert score['functional_parts'] == 0


def test_regrasp_audit_replaces_legacy_underestimated_lift(monkeypatch, tmp_path):
    import audit_regrasp
    monkeypatch.setattr(compare.paired, 'summarize_trial', lambda _: dict(status='completed', completed=False,
        reported_finish={'status':'success'}, physical_steps_after_terminal=0))
    monkeypatch.setattr(audit_regrasp, 'evaluate', lambda frames, calls: dict(completed=True))
    path = tmp_path/'bench/native-feedback-truth.jsonl'
    path.parent.mkdir()
    path.write_text('{"step": 1}\n')
    score = compare.score_episode(tmp_path, 'placement')
    assert score['completed'] and score['correctly_confirmed_and_stopped']
