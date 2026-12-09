import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

spec = importlib.util.spec_from_file_location('paired_check', Path(__file__).with_name('paired.py'))
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


def test_instrumentation_preserves_geometry_only_observation_arguments():
    calls, events = [], []
    def measure(self,state,*,semantic=True):
        calls.append(semantic)
        return dict(status='observed',step=7)
    observer = NS(primitives=NS(env=NS(get_status=lambda:{'step':7})),
        loop=NS(recovery=NS(phases=NS(event=lambda name,**data:events.append((name,data))))))
    result = paired.record_measurement(measure)(observer,NS(reference='object-1'),semantic=False)
    assert calls == [False] and result == {'status':'observed','step':7}
    assert events[0][0] == 'paired_measurement' and events[0][1]['packet'] is result


def test_unknown_view_is_not_useful_until_new_geometry_or_identity_arrives():
    missing = {'status': 'observed', 'source': {'status': 'unknown'}}
    known = {'status': 'observed', 'source': {'status': 'ok', 'sigma_m': .004}}
    assert not paired.view_assessment(missing, missing, 'unknown', 'unknown')['useful']
    assert paired.view_assessment(missing, known, 'unknown', 'unknown')['useful']
    assert paired.view_assessment(missing, missing, 'unknown', 'confirmed')['useful']


def test_incomplete_or_infrastructure_pairs_do_not_enter_effect_estimate(tmp_path):
    a = dict(case='placement', eval_seed=0, mode='baseline', valid_episode=True)
    b = dict(case='placement', eval_seed=0, mode='migrated', valid_episode=False)
    paired.aggregate(tmp_path, [a, b])
    summary = json.loads((tmp_path/'summary.json').read_text())
    assert summary['completed_pairs'] == 0 and len(summary['episodes']) == 2


def test_missing_episode_is_retained_as_unverified(tmp_path):
    row = paired.summarize_trial(tmp_path)
    assert row['status'] == 'missing_result'
    assert not row['completed'] and not row['correctly_confirmed_and_stopped']
    assert row['effective_observation_packets'] == 0
