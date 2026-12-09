"""Ablations isolate prompts without adding execution or auxiliary calls."""
import copy
import hashlib
import json
from argparse import Namespace
from pathlib import Path

import pytest

from pyrualean.arms import ArmToolkit
from pyrualean.ablation_v17 import validate_options, effective_config
from pyrualean.minimal_fusion import MinimalFusionHarness, NEXT_ACTION_PROMPT
from pyrualean.migrations import cli_migration, configure_migration
from pyrualean.progress_lite import ProgressLiteHarness
from pyrualean.robodojo import RobodojoRobot
from pyrualean.static_rule_reminders import STATIC_RULES
from pyrualean.openai_runtime import run_openai_agent
from tests.test_openai_runtime import ScriptedTransport, _reply
from tests.test_openvl_routed import Candidates
from tests.test_robodojo import FakeRobodojoBackend

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT/'integrations/migrations/general_harness'
PROFILES = ['pos', 'fusion', 'next_action']


@pytest.mark.parametrize('terminal',[True,False])
@pytest.mark.parametrize('approved',[True,False])
def test_local_completion_registers_evidence_then_requests_whole_task_review(configure,terminal,approved):
    from types import SimpleNamespace
    from pyrualean.arms import ArmResult
    from tests.test_pos_harness import Script,audit
    _,_,_,_,kit=configure('fusion')
    h=kit.general_harness
    state=SimpleNamespace(terminal_reached=terminal,reference='bound-interaction')
    h.interaction_recovery=SimpleNamespace(loop=SimpleNamespace(current=state),latest=None,operation_assistance=False)
    result=h.after_tool('python',ArmResult({'interaction_perception':[{'instance_id':'one','status':'confirmed'}],
        'images':['cam_head.png']},[b'image']),[])
    assert h.completion_pending()==terminal and kit.finish is None
    assert 'interaction_perception' in json.loads(h.evidence[f'obs-{h.sequence}']['text'])['result']
    if terminal:
        assert result.result['completion_review']['completion_review_pending']
        h.options['repair_attempts']=0
        candidate=copy.deepcopy(h.belief)
        if approved:candidate.update(epistemic=[],achievement=[],active_gap=None)
        h.before_request(Script(candidate,{**audit(accepted=approved),
            'directive':{'goal_id':None if approved else 'a-root','mode':'complete' if approved else 'observe',
                         'next_step':'Review outcome','decision_critical_missing':None,'why_change':'Outcome'},
            'completion':{'status':'satisfied' if approved else 'unknown','evidence':['obs-1-image-0'],'reason':'Outcome image'}}))
        assert (kit.finish is not None)==approved
        assert state.terminal_reached==approved


def test_shadow_reports_do_not_change_planner_prompt_or_context(configure):
    from types import SimpleNamespace
    _, _, _, _, kit = configure('fusion')
    harness = kit.general_harness
    prompt = harness.prompt()
    context = copy.deepcopy(harness.decision_context())
    for status in ('confirmed', 'unknown', 'stationary'):
        harness.interaction_observer = SimpleNamespace(latest=[{'status': status}])
        assert harness.prompt() == prompt
        assert harness.decision_context() == context


@pytest.mark.parametrize('approved',[True,False])
def test_one_current_observation_rechecks_unknown_without_replaying_motion(configure,approved):
    from types import SimpleNamespace
    from pyrualean.arms import ArmResult
    from tests.test_pos_harness import Script,audit
    _,_,_,robo,kit=configure('fusion')
    h=kit.general_harness
    state=SimpleNamespace(terminal_reached=True,reference='same-interaction')
    h.interaction_recovery=SimpleNamespace(loop=SimpleNamespace(current=state),latest=None,operation_assistance=False)
    h.after_tool('python',ArmResult({'images':['cam_head.png']},[b'image']),[])
    h.options['repair_attempts']=0
    def review(status,ref):
        return {**audit(),'directive':{'goal_id':'a-root','mode':'observe','next_step':'Inspect the occluded relation.',
                 'decision_critical_missing':'Relation','why_change':'Need a visible outcome'},
                'completion':{'status':status,'evidence':[ref],'reason':'Relation'}}
    h.before_request(Script(copy.deepcopy(h.belief),review('unknown','obs-1-image-0')))
    assert h._completion_observation_pending and not h.completion_pending()
    # A text query and a historical display do not trigger another audit.
    h.after_tool('query',ArmResult({'stdout':'still holding'}),[])
    h.after_tool('Recall_Images',ArmResult({'images':['display_old.png']},[b'old']),[])
    assert not h.completion_pending()
    h.after_tool('Visual_Grounding_Tool',ArmResult({'images':['cam_head.png']},[b'new']),[])
    assert h.completion_pending() and kit.finish is None
    candidate=copy.deepcopy(h.belief)
    if approved:candidate.update(epistemic=[],achievement=[],active_gap=None)
    h.before_request(Script(candidate,review('satisfied' if approved else 'unknown','obs-4-image-0')))
    assert (kit.finish is not None)==approved
    assert not h._completion_observation_pending
    if not approved:
        h.after_tool('Visual_Grounding_Tool',ArmResult({'images':['cam_head.png']},[b'next']),[])
        assert not h.completion_pending()  # No automatic audit loop on unchanged uncertainty.
    assert not any(r.stateful for r in robo._ledger.records)


@pytest.mark.parametrize('approved',[True,False])
def test_runtime_executes_pending_view_and_reaudits_without_planner_observation(configure,tmp_path,approved):
    from types import SimpleNamespace
    from pyrualean.interaction_loop import InteractionLoop
    from tests.test_pos_harness import audit
    _,_,backend,robo,kit=configure('fusion')
    h=kit.general_harness
    state=SimpleNamespace(terminal_reached=False,reference='same-instance',holder='left',
                          target=object(),reason='review_unknown')
    loop=InteractionLoop.__new__(InteractionLoop)
    loop.current=state;loop.robo=robo
    loop.observer=SimpleNamespace(primitives=SimpleNamespace(env=SimpleNamespace(
        get_status=lambda:{'step':backend.env_steps()})))
    observed=[]
    left_before=robo.state().left.tcp_pos
    def move_observer(arm,**kw):
        observed.append((arm,kw))
        robo.move_to([.2,-.1,.9],arm='right',gripper=robo.OPEN)
        return True
    loop.reobserve=move_observer
    loop.publish=lambda reason,**kw:dict(reason=reason,**kw)
    robo.observe_interaction=loop.observe_review
    h.interaction_recovery=SimpleNamespace(loop=loop,latest=None,operation_assistance=False,
        execute=lambda execute,code,step,**kw:execute(code,**kw))
    h.execute_finish({'status':'success','summary':'Review the relation'},kit._finish)
    directive={'goal_id':'a-root','mode':'observe','next_step':'Inspect a different view.',
               'decision_critical_missing':'Same-instance relation','why_change':'Current view is ambiguous'}
    h.options['repair_attempts']=0
    candidate=copy.deepcopy(h.belief)
    if approved:candidate.update(epistemic=[],achievement=[],active_gap=None)
    report={**audit(),'completion':{'status':'satisfied' if approved else 'unknown',
                'evidence':['obs-1-image-0'],'reason':'New view'},'directive':directive}
    if approved:report['directive']={**directive,'goal_id':None,'mode':'complete','decision_critical_missing':None}
    initial_report={**audit(),'directive':directive,
        'completion':{'status':'unknown','evidence':['obs-0'],'reason':'Same-instance relation'}}
    responses=[_reply([('initial_belief','submit_harness_state',{'payload':copy.deepcopy(h.belief)})]),
               _reply([('initial_audit','submit_harness_state',{'payload':initial_report})]),
               _reply([('belief','submit_harness_state',{'payload':candidate})]),
               _reply([('audit','submit_harness_state',{'payload':report})])]
    if not approved:responses.append(_reply([('stop','finish',{'status':'stuck','summary':'Still ambiguous'})]))
    transport=ScriptedTransport(responses)
    result=run_openai_agent('Task',[],kit,model='offline',base_url='http://unused/v1',api_key=None,
        transport=transport,budget_s=60,auxiliary_budget_s=8,auxiliary_stage_budget_s=2,
        auxiliary_round_budget_s=4,max_turns=2,max_requests=6,out_dir=tmp_path/'runtime-view')
    assert len(observed)==1 and observed[0][0]=='left'
    assert observed[0][1]['review_question']=='Same-instance relation'
    assert robo.state().left.tcp_pos==left_before
    assert kit.finish['status']==('success' if approved else 'stuck')
    assert result['python_cells']==1 and result['auxiliary_requests']==4
    assert result['requests']==4+int(not approved)
    events=[json.loads(line) for line in (tmp_path/'runtime-view/openai_events.jsonl').read_text().splitlines()]
    assert sum(e['type']=='runtime_observation' for e in events)==1
    assert len(result['request_profile'])==result['requests']
    new=[e for e in h.evidence.values() if e.get('sequence')==1 and e.get('type')=='image']
    assert len(new)==3 and all(e['current_eligible'] for e in new)
    assert all(e['openvl_source']['source_step']==backend.env_steps() for e in new)


@pytest.mark.parametrize('holder,released',[(None,None),('left',None),(None,9)])
def test_readonly_count_without_a_review_question_does_not_move(configure,holder,released):
    from types import SimpleNamespace
    _,_,_,_,kit=configure('fusion');h=kit.general_harness
    state=SimpleNamespace(reference='bound',target=object(),holder=holder,released_step=released)
    h.interaction_recovery=SimpleNamespace(loop=SimpleNamespace(current=state))
    h.no_execution_cells=4
    action=h.next_observation(remaining_s=30,auxiliary_remaining_s=10)
    assert action is None
    assert h.next_observation(remaining_s=30,auxiliary_remaining_s=10) is None


def test_unavailable_review_does_not_request_physical_observation(configure):
    from types import SimpleNamespace
    from tests.test_pos_harness import Script
    _,_,_,_,kit=configure('fusion');h=kit.general_harness
    h.options['repair_attempts']=0
    state=SimpleNamespace(reference='bound',terminal_reached=True,holder='left',target=object())
    h.interaction_recovery=SimpleNamespace(loop=SimpleNamespace(current=state))
    h.execute_finish({'status':'success','summary':'Review outcome'},kit._finish)
    h.before_request(Script({'invalid':'belief'}))
    assert h.last_completion['status']=='unknown'
    assert h._completion_observation_pending is None
    assert h.next_observation(remaining_s=30,auxiliary_remaining_s=10) is None


@pytest.fixture
def configure(tmp_path, monkeypatch):
    import pyrualean.openvl_routed as routed
    original = routed.OpenVLRoutedAdapter
    monkeypatch.setattr(routed, 'OpenVLRoutedAdapter', lambda *a, **kw:
                        original(*a, **kw, segmenter=Candidates()))
    counter = 0
    def build(profile='fusion', rules=False, label=None):
        nonlocal counter
        counter += 1
        label = label or profile + ('_rules' if rules else '')
        config = cli_migration(Namespace(general_harness_config=CONFIGS/f'ablation_{label}.json', runtime='openai'))
        backend = FakeRobodojoBackend()
        robo = RobodojoRobot(backend)
        kit = ArmToolkit(robo, arm='cells', workspace=tmp_path/str(counter)/'workspace',
                         images='on-demand', feedback='pure')
        record = configure_migration(kit, config, task='Insert all three tubes', initial_images={})
        return config, record, backend, robo, kit
    return build


@pytest.mark.parametrize('profile', PROFILES)
def test_rules_toggle_changes_only_executor_prompt(configure, profile):
    c0, r0, _, _, k0 = configure(profile)
    c1, r1, _, _, k1 = configure(profile, rules=True)
    assert {k:v for k,v in c0.items() if k != 'static_rules'} == {
        k:v for k,v in c1.items() if k != 'static_rules'}
    assert k1.general_harness.prompt() == k0.general_harness.prompt() + '\n' + STATIC_RULES
    assert k0.get_tools_spec() == k1.get_tools_spec()
    assert '# Failure dependencies' not in k1.general_harness.prompt()
    assert effective_config(c0) == effective_config(c1)
    assert r1['adaptation']['v17_ablation']['static_rules_sha256'] == hashlib.sha256(STATIC_RULES.encode()).hexdigest()


def test_pos_is_original_progresslite_without_openvl_or_fusion_context(configure, tmp_path):
    config, record, _, _, kit = configure('pos')
    assert isinstance(kit.general_harness, ProgressLiteHarness)
    assert not isinstance(kit.general_harness, MinimalFusionHarness)
    assert kit.evidence_adapter is None and 'native' not in record
    direct_kit = ArmToolkit(RobodojoRobot(FakeRobodojoBackend()), arm='cells', workspace=tmp_path/'direct')
    direct_kit.general_harness = ProgressLiteHarness(direct_kit, {'kind':'pos_progress_lite'}, 'Insert all three tubes')
    assert kit.general_harness.prompt() == direct_kit.general_harness.prompt()
    assert kit.get_tools_spec() == direct_kit.get_tools_spec()
    assert [t['name'] for t in kit.get_tools_spec()] == ['python','finish']


def test_next_action_diff_is_one_executor_prompt_suffix(configure):
    c0, _, _, _, k0 = configure('fusion')
    c1, _, _, _, k1 = configure('next_action')
    assert k1.general_harness.prompt() == k0.general_harness.prompt() + NEXT_ACTION_PROMPT
    assert k0.get_tools_spec() == k1.get_tools_spec()
    assert k0.general_harness.action_focus is k1.general_harness.action_focus is None
    assert k0.general_harness.call_reliability is k1.general_harness.call_reliability is None
    assert k0.general_harness.dependency_mode == k1.general_harness.dependency_mode == 'off'
    assert k0.general_harness.reflection is k1.general_harness.reflection is None


@pytest.mark.parametrize('profile', PROFILES)
@pytest.mark.parametrize('rules', [False, True])
def test_real_runtime_executes_one_action_and_no_new_aux_calls(configure, tmp_path, profile, rules):
    _, _, _, robo, kit = configure(profile, rules)
    kit._globals['executions'] = 0
    transport = ScriptedTransport([
        _reply([('grip','python',{'code':"executions+=1\nrobo.set_gripper('right',robo.CLOSE)"})]),
        _reply([('stop','finish',{'status':'stuck','summary':'offline scripted check'})])])
    result = run_openai_agent(kit.general_harness.prompt(), [], kit, model='offline',
        base_url='http://unused/v1', api_key=None, transport=transport, budget_s=60,
        max_turns=3, max_requests=3, auxiliary_budget_s=0, out_dir=tmp_path/'runtime')
    assert result['requests'] == 2 and result['auxiliary_requests'] == 0
    assert result['python_cells'] == 1 and not result['errors']
    assert kit._globals['executions'] == 1
    assert len([r for r in robo._ledger.records if r.stateful]) == 1
    for request in transport.requests:
        # PyRUA sends the initial task/instruction prompt as a user message.
        texts = []
        for message in request['body']['messages']:
            content = message.get('content', '')
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                texts.extend(p.get('text', '') for p in content if p.get('type') == 'text')
        assert sum(text.count(STATIC_RULES) for text in texts) == int(rules)


@pytest.mark.parametrize('profile', PROFILES)
def test_original_success_audit_cannot_be_bypassed(configure, profile):
    _, _, _, _, kit = configure(profile, True)
    pending = kit.execute_tool('finish', {'status':'success', 'summary':'unsupported completion'})
    assert pending.result['completion_review_pending'] and kit.finish is None


def test_v15_switches_reconnect_existing_components_separately(configure):
    _, _, _, _, focused = configure(label='v15_focus')
    _, _, _, _, reliable = configure(label='v15_reliability')
    assert focused.general_harness.action_focus is not None
    assert focused.general_harness.call_reliability is None
    assert reliable.general_harness.action_focus is None
    assert reliable.general_harness.call_reliability is not None
    props = next(t for t in focused.get_tools_spec() if t['name']=='python')['input_schema']['properties']['step']['properties']
    assert 'focus' in props and 'dependencies' not in props
    assert '# Observation for the next action' not in focused.general_harness.prompt()


@pytest.mark.parametrize('patch', [
    {'dependency_mode':'advisory'}, {'profile':'typo'}, {'static_rules':1},
    {'profile':'pos','reliability':True}, {'profile':'pos','openvl':{}},
    {'profile':'next_action','action_focus':True}, {'pos':{'kind':'pos'}},
    {'openvl':{'enabled':False}},
])
def test_invalid_or_confounding_profiles_rejected(patch):
    config = json.loads((CONFIGS/'ablation_fusion.json').read_text())
    config.update(patch)
    with pytest.raises(ValueError):
        validate_options(config)


def test_reminders_match_frozen_v15_text():
    assert STATIC_RULES == (ROOT/'FROZEN_RULES.txt').read_text()
    assert hashlib.sha256(STATIC_RULES.encode()).hexdigest() == 'c7fad68f7f8afe068e1e5838cefa4b6b557d00d2c7d7681239094033140c75d0'
