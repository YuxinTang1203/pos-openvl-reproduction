"""Carry action history and delivered comparison evidence into the existing review."""
import copy
import json
from types import SimpleNamespace

import pytest

from pyrualean.arms import ArmResult
from pyrualean.openai_runtime import parse_harness_payload
from pyrualean.progress_lite import ProgressLiteHarness
from tests.test_openai_runtime import _reply
from tests.test_pos_harness import harness, belief, observe, Script, audit


def test_observed_history_survives_motion_without_becoming_current(tmp_path):
    h = harness(tmp_path)
    observe(h)
    candidate = belief('obs-1')
    candidate['world']['states'][0].update(property='command issued',value='CLOSE',status='historical')
    h.belief = h._validate(candidate)
    observe(h)
    assert h.belief['world']['states'][0]['status']=='historical'
    assert h._validate(candidate)['world']['states'][0]['status']=='historical'
    candidate['world']['states'][0]['status']='current'
    with pytest.raises(ValueError,match='temporally eligible'):
        h._validate(candidate)


def test_history_still_requires_a_physical_source(tmp_path):
    h = harness(tmp_path)
    candidate=belief('obs-0')  # The initial task instruction is not physical evidence.
    candidate['world']['states'][0]['status']='historical'
    with pytest.raises(ValueError,match='physical source'):
        h._validate(candidate)


def test_structured_identity_survives_tool_registration(tmp_path):
    h=harness(tmp_path)
    receipt={'instance_id':'bound','status':'confirmed','preclose_native_step':3,'after_native_step':8}
    observe(h,result=ArmResult({'interaction_perception':[receipt]}))
    assert json.loads(h.evidence['obs-1']['text'])['result']['interaction_perception']==[receipt]


@pytest.mark.parametrize('current_after', [True,False])
def test_before_after_images_and_structured_identity_reach_the_review(tmp_path,current_after):
    h=ProgressLiteHarness(SimpleNamespace(arm='cells',workspace=tmp_path/'workspace'),
                         {'kind':'pos_progress_lite','repair_attempts':0},'Complete the requested relation')
    names=['cam_head.before_close_10.png','cam_head.after_lift_20.png']
    receipt={'instance_id':'instance-7','status':'confirmed','preclose_native_step':10,
             'after_native_step':20,'selected_motion':{'status':'confirmed'},'comparison_images':names}
    public={'interaction_perception':[receipt], 'image_provenance':{
        names[0]:{'phase':'before_close','native_step':10,'current_at_delivery':False},
        names[1]:{'phase':'after_lift','native_step':20,'current_at_delivery':current_after}}}
    h.sequence=1;h.motion_epoch=3
    h._observe('python',public,[{'tool':'grip','summary':{'holding':True}}],[(n,b'png') for n in names])
    assert not h.evidence['obs-1-image-0']['current_eligible']
    assert h.evidence['obs-1-image-0']['historical_eligible']
    assert h.evidence['obs-1-image-1']['current_eligible']==current_after
    model=Script(copy.deepcopy(h.belief),{**audit(), 'directive':{
        'goal_id':'a-root','mode':'observe','next_step':'Inspect','decision_critical_missing':None,'why_change':'Evidence'}})
    h.before_request(model)
    data=model.calls[0]['payload']
    assert set(data['evidence_delivery']['attached_image_ids'])=={'obs-1-image-0','obs-1-image-1'}
    body=json.loads(next(e['text'] for e in data['new_evidence'] if e['id']=='obs-1'))
    assert body['result']['interaction_perception']==[receipt]


def test_localization_filter_keeps_identity_receipts(tmp_path):
    h=ProgressLiteHarness(SimpleNamespace(arm='cells',workspace=tmp_path/'workspace'),
                         {'kind':'pos_progress_lite'},'Task')
    receipt={'instance_id':'bound-target','status':'confirmed'}
    payload={'new_evidence':[{'id':'obs-1','text':json.dumps({'actions':[{'tool':'locate','summary':{'top_z':.7951}}],
             'result':{'stdout':'height .7951','interaction_perception':[receipt]}})}]}
    original=copy.deepcopy(payload)
    result=h._completion_payload(payload)
    assert payload==original and '.7951' not in result['new_evidence'][0]['text']
    assert json.loads(result['new_evidence'][0]['text'])['result']['interaction_perception']==[receipt]


def test_only_complete_payload_can_recover_missing_outer_brace():
    raw='{"payload":{"accepted":false,"completion":{"status":"unknown"}}}'
    response=_reply([('r','submit_harness_state',raw[:-1])])
    original=copy.deepcopy(response)
    parsed,kind=parse_harness_payload(response)
    assert parsed==json.loads(raw)['payload'] and kind=='tool_missing_envelope_close'
    assert response==original
    for malformed in (raw[:-2], '{"payload":{"accepted":tru', raw[:-1]+',"other":1', raw[:-1]+'junk'):
        assert parse_harness_payload(_reply([('r','submit_harness_state',malformed)]))[0] is None


@pytest.mark.parametrize('verdict', ['satisfied','unknown','violated'])
def test_string_encoded_completion_does_not_change_the_verdict(tmp_path,verdict):
    h=ProgressLiteHarness(SimpleNamespace(arm='cells',workspace=tmp_path/'workspace'),
        {'kind':'pos_progress_lite','repair_attempts':0},'Task',{'cam_head':b'image'})
    completed=[]
    h.execute_finish({'status':'success'},lambda args: (completed.append(args),ArmResult({}))[1])
    candidate=belief();candidate.update(epistemic=[],achievement=[],active_gap=None)
    review={**audit(None),'completion':json.dumps({'status':verdict,'evidence':['obs-0-image-0'],'reason':'Outcome image'}),
        'directive':{'goal_id':None,'mode':'complete','next_step':'Stop','decision_critical_missing':None,'why_change':'Outcome'}}
    h.before_request(Script(candidate,review))
    assert bool(completed)==(verdict=='satisfied')
    assert isinstance(review['completion'],str)


@pytest.mark.parametrize('long_reason',[False,True])
def test_unknown_review_keeps_its_question_and_concrete_observation(tmp_path,long_reason):
    h=ProgressLiteHarness(SimpleNamespace(arm='cells',workspace=tmp_path/'workspace'),
        {'kind':'pos_progress_lite','repair_attempts':0},'Task',{'cam_head':b'image'})
    completed=[]
    h.execute_finish({'status':'success'},lambda args: completed.append(args))
    reason='The wrist shows the object, but its identity against the pre-close view remains unresolved.'
    if long_reason:reason*=9
    directive={'goal_id':'e1','mode':'observe','next_step':'Show a fresh wrist frame beside the pre-close original.',
               'decision_critical_missing':'Does the texture match the selected instance?',
               'why_change':'Identity remains undecided; preserve the held object.'}
    report={**audit(), 'completion':{'status':'unknown','evidence':['obs-0-image-0'],'reason':reason},
            'directive':directive}
    original=copy.deepcopy(report)
    h.before_request(Script(belief(),report))
    assert h.last_status=='committed' and not completed
    assert h.last_completion==report['completion']
    assert h.directive=={**directive,'goal_id':'task-root'}
    assert report==original


@pytest.mark.parametrize('current_after',[True,False])
def test_interaction_capture_time_survives_the_full_openvl_pos_bridge(robo,tmp_path,current_after):
    from tests.test_composite_harness import setup
    kit=setup(robo,tmp_path,reflection=False)
    kit.execute_tool('python',{'code':'robo.move_to([0,0,.6])'})
    step=robo._backend.env_steps()
    pixels=robo.artifact('cam_head.png')
    names=['cam_head.before_close.png','cam_head.after_lift.png']
    result=ArmResult({'images':names,'image_provenance':{
        names[0]:{'camera':'cam_head','phase':'before_close','native_step':step-1,'current_at_delivery':False},
        names[1]:{'camera':'cam_head','phase':'after_lift','native_step':step if current_after else step-1,
                  'current_at_delivery':current_after}}},[pixels,pixels])
    kit.evidence_adapter.before_tool(name='python',args={'code':'pass'})
    result=kit.evidence_adapter.after_tool(result)
    h=kit.general_harness
    h.after_tool('python',result,[])
    before=h.evidence[f'obs-{h.sequence}-image-0']
    after=h.evidence[f'obs-{h.sequence}-image-1']
    assert before['openvl_source']['source_step']==step-1
    assert not before['current_eligible'] and not before['openvl_source']['current_camera_pixels']
    assert after['current_eligible']==current_after
    assert after['openvl_source']['current_camera_pixels']==current_after
