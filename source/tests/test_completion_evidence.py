import copy
import json
from types import SimpleNamespace

import pytest
from pyrualean.arms import ArmResult
from pyrualean.progress_lite import ProgressLiteHarness
from pyrualean.completion_evidence import motion_receipts, review_context
from tests.test_pos_harness import Script, belief, audit


def setup(tmp_path, monkeypatch):
    monkeypatch.setenv('PYRUA_COHERENT_COMPLETION', '1')
    return ProgressLiteHarness(SimpleNamespace(arm='cells', workspace=tmp_path/'workspace'),
        {'kind':'pos_progress_lite', 'repair_attempts':1}, 'Grasp the target and lift about 6 cm',
        initial_images={'cam_left_wrist':b'image'})


def review(status='satisfied'):
    return {**audit(None), 'completion':dict(status=status, evidence=['obs-0-image-0'],
        reason='Independent public-pixel review'), 'directive':dict(goal_id=None,
        mode='complete',next_step='Report observed outcome',decision_critical_missing=None,
        why_change='Current outcome')}


def test_contradictory_satisfied_review_requires_model_repair_before_finish(tmp_path,monkeypatch):
    h=setup(tmp_path,monkeypatch);finished=[]
    h.execute_finish({'status':'success'},lambda args:finished.append(args) or ArmResult({'ok':True}))
    incomplete=belief();complete=copy.deepcopy(incomplete)
    complete.update(epistemic=[],achievement=[],active_gap=None)
    raw_review=review();original=copy.deepcopy(raw_review)
    calls=Script(incomplete,raw_review,complete,review())
    h.before_request(calls)
    assert [c['role'] for c in calls.calls]==['pos_belief','pos_sentinel','pos_repair','pos_sentinel']
    assert 'retains unresolved gaps' in calls.calls[2]['payload']['repair_issues'][0]
    assert raw_review==original
    assert h.belief==complete and len(finished)==1
    packets=[c['payload']['completion_evidence'] for c in calls.calls]
    assert all(p==packets[0] for p in packets)


@pytest.mark.parametrize('status',['unknown','violated'])
def test_negative_review_cannot_finish_even_with_an_empty_candidate(tmp_path,monkeypatch,status):
    h=setup(tmp_path,monkeypatch);finished=[]
    h.execute_finish({'status':'success'},lambda args:finished.append(args) or ArmResult({'ok':True}))
    empty=belief();empty.update(epistemic=[],achievement=[],active_gap=None)
    calls=Script(empty,review(status),belief(),review(status))
    h.before_request(calls)
    assert not finished and h.completion_approved is None
    assert h.belief['epistemic'] and h.last_status=='committed'


def test_repair_unavailable_keeps_success_blocked(tmp_path,monkeypatch):
    h=setup(tmp_path,monkeypatch);finished=[]
    h.execute_finish({'status':'success'},lambda args:finished.append(args))
    h.before_request(Script(belief(),review(),None))
    assert not finished and h.completion_approved is None
    assert h.last_status!='committed'


def test_shared_receipts_preserve_negative_and_historical_status():
    reports=[dict(instance_id='one',status='stationary',selected_motion=dict(
        status='stationary',tracker='cotracker3',surviving_points=60,checkpoints=[dict(lift_mm=60.)]),
        evidence=dict(tcp_delta_m=[0,0,.06]))]
    receipt=motion_receipts(reports)
    assert receipt[0]['status']=='stationary' and receipt[0]['motion']['status']=='stationary'
    assert receipt[0]['motion']['checkpoints']==[dict(tcp_lift_mm=60.)]
    assert reports[0]['selected_motion']['checkpoints']==[dict(lift_mm=60.)]
    evidence={'old':dict(type='tool',motion_epoch=1,text=json.dumps(dict(result=dict(interaction_evidence=receipt)))),
              'image':dict(type='image',motion_epoch=1,current_eligible=True,
                           openvl_source=dict(camera='cam_left_wrist'))}
    original=copy.deepcopy(evidence)
    context=review_context(evidence,2,{'image'})
    assert context['interaction_receipts'][0]['same_motion_epoch'] is False
    assert context['attached_images'][0]['current_eligible'] is False
    assert evidence==original


def test_final_repair_capacity_stays_within_original_shared_caps(tmp_path,monkeypatch):
    h=setup(tmp_path,monkeypatch)
    h.schedule=SimpleNamespace(decide=lambda **kw:dict(due=True,allowance_s=20.,reason='event_due'))
    kw=dict(remaining=90.,total=600.,spent=30.,auxiliary=100.,round_limit=80.,minimum=20.)
    assert h.maintenance_plan(**kw)['allowance_s']==20.
    h.finish_requested=True
    result=h.maintenance_plan(**kw)
    assert result['allowance_s']==70.
    assert result['allowance_s']<=min(kw['round_limit'],kw['remaining'],kw['auxiliary']-kw['spent'])
    monkeypatch.delenv('PYRUA_COHERENT_COMPLETION')
    assert h.maintenance_plan(**kw)['allowance_s']==20.


def test_already_delivered_native_report_enters_shared_measurements():
    report=dict(instance_id='one',status='confirmed',selected_motion=dict(
        status='confirmed',checkpoints=[dict(lift_mm=62.5)]))
    evidence={'obs-3':dict(type='tool',motion_epoch=4,text=json.dumps(dict(
        result=dict(interaction_perception=[report]))))}
    context=review_context(evidence,4,set())
    receipt=context['interaction_receipts'][0]
    assert receipt['evidence_id']=='obs-3' and receipt['same_motion_epoch']
    assert receipt['measurements'][0]['motion']['checkpoints']==[dict(tcp_lift_mm=62.5)]
