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


def test_audit_delivery_distinguishes_reattachment_from_new_observation(tmp_path):
    payload = dict(available_evidence=[dict(id='wrist', motion_epoch=3,
        current_eligible=True, openvl_source=dict(camera='cam_left_wrist'))],
        new_evidence=[dict(id='read_only_text')], motion_epoch=3,
        evidence_delivery=dict(sequence=8, attached_image_ids=['wrist'],
                               not_provided_reference_ids=['older_image']))
    call = dict(role='pos_sentinel', request=12,
                messages=[dict(role='user', content=[dict(type='text',
                    text=json.dumps(payload)+'\nImage labels follow.')])])
    (tmp_path/'harness_model_calls.jsonl').write_text(json.dumps(call)+'\n')
    row = report.audit_delivery(tmp_path)[0]
    assert row['attached_images'][0] == dict(id='wrist', camera='cam_left_wrist',
        motion_epoch=3, current_eligible=True, from_pending=False)
    assert row['missing_reference_ids'] == ['older_image']
