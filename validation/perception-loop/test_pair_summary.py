"""An omitted movement verdict must not discard completed episode results."""
import json

import run_observation_pairs as runner


def test_missing_movement_is_reported_separately_from_true_and_false(tmp_path, monkeypatch):
    episode=tmp_path/'pairs'/'case'/'case'/'simple'
    episode.mkdir(parents=True)
    row=dict(mode='simple',valid_episode=True,completed=True,
        grasp_correctly_confirmed=True,physically_verified_finish=False,
        correctly_confirmed_and_stopped=False,observation_effects=dict(
            useful_moved_operations=1,unproductive_moved_operations=0,physical_steps=4))
    (episode/'scored.json').write_text(json.dumps(row))
    monkeypatch.setattr(runner,'inspect',lambda _:dict(runtime_observation_calls=[1,2,3,4],
        observation_reports=[{'moved':True},{'moved':False},{'moved':None},{}],
        completion_rechecks=0,completion_statuses=['unknown'],api_wait_s=12.))
    report,audits=runner.build_summary(tmp_path,1)
    audit=report['episodes'][0]['execution_audit']
    assert audit['runtime_observation_calls']==4
    assert audit['runtime_observation_moves']==1
    assert audit['runtime_observation_unknown']==2
    assert report['by_version']['simple']['grasp_successes']==1
    assert report['by_version']['simple']['physically_verified_finishes']==0
    assert len(audits)==1
    assert json.loads((episode/'scored.json').read_text())==row
