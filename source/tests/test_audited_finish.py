from types import SimpleNamespace
import pytest
from pyrualean.arms import ArmResult
from pyrualean.pos_v4 import ScheduledPoSHarness
from pyrualean.pos_harness import PoSHarness
from pyrualean.progress_lite import ProgressLiteHarness
from tests.test_pos_harness import Script, belief, audit
import json
import copy


@pytest.mark.parametrize('status', ['satisfied', 'violated', 'unknown'])
@pytest.mark.parametrize('long_advice', [False, True])
def test_progress_completion_resolves_without_an_extra_executor_turn(tmp_path, status, long_advice):
    kit = SimpleNamespace(arm='cells', workspace=tmp_path/'workspace')
    h = ProgressLiteHarness(kit, {'kind':'pos_progress_lite', 'repair_attempts':0},
                            'Place the selected object on its support',
                            initial_images={'cam_head': b'image'})
    calls = []
    def finish(args):
        calls.append(args)
        return ArmResult({'ok': True})
    result = h.execute_finish({'status':'success'}, finish)
    assert 'error' not in result.result
    candidate = belief()
    if status == 'satisfied':
        candidate.update(epistemic=[], achievement=[], active_gap=None)
    review = {**audit(None), 'completion': {'status':status,
        'evidence':['obs-0-image-0'], 'reason':'Current visual outcome'},
        'directive':{'goal_id':'a1' if status != 'satisfied' else None,
            'mode':'recover' if status != 'satisfied' else 'complete',
            'next_step':'Regrasp the object', 'decision_critical_missing':None,
            'why_change':'Original recommendation'}}
    if long_advice:
        review['directive'].update(next_step='Inspect current images. '*50,
            decision_critical_missing='Visible relation. '*50, why_change='Check evidence. '*50)
        review['completion']['reason']='Current visual outcome supports this reported verdict. '*20
    original = copy.deepcopy(review)
    h.before_request(Script(candidate, review))
    assert review == original
    assert len(calls) == int(status == 'satisfied')
    if status == 'satisfied':
        assert len(h.directive['next_step']) <= 400
        assert len(h.directive['why_change']) <= 240
    if status == 'unknown':
        assert h.directive['mode'] == 'observe'
    h.before_request(Script())
    assert len(calls) == int(status == 'satisfied')


def test_old_height_or_undelivered_image_cannot_support_completion_verdict(tmp_path):
    h = ProgressLiteHarness(SimpleNamespace(arm='cells', workspace=tmp_path/'workspace'),
        {'kind':'pos_progress_lite'}, 'Place object', initial_images={'cam_head': b'image'})
    payload={'evidence_delivery':{'attached_image_ids':['obs-0-image-0']}}
    for refs in (['obs-0'], ['old-locate'], []):
        for status in ('violated', 'satisfied'):
            assert h._completion_verdict({'completion':{'status':status,'evidence':refs}}, payload)['status']=='unknown'
    h.motion_epoch += 1
    assert h._completion_verdict({'completion':{'status':'violated','evidence':['obs-0-image-0']}}, payload)['status']=='unknown'


def test_completion_excludes_localization_without_mutating_execution_evidence(tmp_path):
    h = ProgressLiteHarness(SimpleNamespace(arm='cells', workspace=tmp_path/'workspace'),
        {'kind':'pos_progress_lite'}, 'Place object')
    text=json.dumps({'actions':[
        {'tool':'locate','summary':{'views':1,'top_z':0.7951,'center_xyz':[-.22,-.0197,.7801]}},
        {'tool':'grip','summary':{'opening':1.0}}],
        'result':{'stdout':'Locate(top_z=0.7951, note=height as measured before)'}})
    payload={'new_evidence':[{'id':'obs-15','text':text}],
             'referenced_evidence':[{'id':'obs-15','text':text}]}
    original=copy.deepcopy(payload)
    result=h._completion_payload(payload)
    assert payload==original
    for key in result:
        assert '0.7951' not in result[key][0]['text']
        assert json.loads(result[key][0]['text'])['actions'][1]['summary']=={'opening':1.0}


@pytest.mark.parametrize('approved', [True, False])
def test_deferred_finish_resolves_only_after_approved_review(monkeypatch, approved):
    h = object.__new__(ScheduledPoSHarness)
    calls = []
    h.sequence = 7
    h.motion_epoch = 2
    h.belief = {'active_gap': None}
    h.schedule = SimpleNamespace(attempted_at=lambda *args: None)
    h.checks = SimpleNamespace(finish_requested=False, after_review=lambda: None,
                              completion_ready=lambda: False)
    h._log = lambda *args, **kw: None
    def finish(args):
        calls.append(args)
        return ArmResult({'ok': True})
    h.execute_finish({'status': 'success', 'summary': 'Observed requested relation'}, finish)
    assert calls == []
    h.checks.completion_ready = lambda: approved
    monkeypatch.setattr(PoSHarness, 'before_request', lambda self, call: 'review')
    assert h.before_request(lambda **kw: None) == 'review'
    assert len(calls) == int(approved)
    h.before_request(lambda **kw: None)
    assert len(calls) == int(approved)  # No retained callback to fire on a later scene.
