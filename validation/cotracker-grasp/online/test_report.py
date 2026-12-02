import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('online_report', Path(__file__).with_name('report.py'))
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_physical_success_does_not_become_policy_finish(tmp_path):
    episode = tmp_path / 'wood-s0/simple'
    episode.mkdir(parents=True)
    score = dict(case='wood', mode='simple', status='timeout', completed=True,
                 grasp_probe=dict(grasp_success=True), reported_finish=None,
                 identity_scoring=dict(explicit_lifts=[dict(truth='carried')]))
    (episode / 'scored.json').write_text(json.dumps(score))
    row = report.summarize(tmp_path)['episodes'][0]
    assert row['physical_grasp_success'] is True
    assert row['reported_finish'] is None
    assert row['correctly_confirmed_and_stopped'] is False
    assert row['wiring_valid'] is False
    assert row['selected_motion'] == []
    (episode / 'loaded-tracker.json').write_text(json.dumps(dict(backend='cotracker3', auto_view=True)))
    (episode / 'fixture-setup.json').write_text(json.dumps(dict(native_steps=19)))
    row = report.summarize(tmp_path)['episodes'][0]
    assert row['wiring_valid'] is True
    assert row['scope'] == 'public_pregrasp_fixture'
