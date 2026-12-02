import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('full_summary',Path(__file__).with_name('summarize.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_appearance_confirmation_is_not_a_trajectory_confirmation():
    rows=[dict(truth='carried',status='confirmed',selected_motion=dict(status='confirmed',appearance=dict(status='confirmed'),flow_trace=[]))]
    trajectory=m.verification(rows,'trajectory');overall=m.verification(rows,'overall')
    assert trajectory['counts']['unknown']==1 and trajectory['confirmation_precision'] is None
    assert overall['counts']['TP']==1 and overall['confirmation_precision']==1


def test_unknown_unscored_and_incorrect_stationarity_are_visible():
    rows=[dict(truth='carried',status='unknown'),dict(truth='unscored',status='confirmed'),dict(truth='other_motion',status='stationary')]
    s=m.verification(rows,'overall')
    assert s['counts']['scored']==2 and s['counts']['unscored']==1
    assert s['unknown_rate']==.5 and s['selective_accuracy']==0.
    assert s['counts']['incorrect_stationary']==1


def test_terminal_timeout_is_not_confused_with_recovered_request(tmp_path):
 import json
 (tmp_path/'result.json').write_text(json.dumps({'openai_returncode':2,'env_steps':0}))
 events=[{'type':'request','ok':False,'error':'TimeoutError: deadline'}]
 (tmp_path/'openai_events.jsonl').write_text('\n'.join(map(json.dumps,events)))
 assert m.runtime_diagnostics(tmp_path)['terminal_request_timeout'] is True
 events.append({'type':'request','ok':True})
 (tmp_path/'openai_events.jsonl').write_text('\n'.join(map(json.dumps,events)))
 assert m.runtime_diagnostics(tmp_path)['terminal_request_timeout'] is False
