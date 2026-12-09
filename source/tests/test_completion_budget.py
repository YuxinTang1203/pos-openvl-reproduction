"""A late finish request must reach the existing review within remaining time."""
import pytest

from pyrualean.arms import ArmResult
from pyrualean.call_reliability import CallReliability
from pyrualean.pos_v4 import EventSchedule
from tests.test_auxiliary_scheduling import Clock, is_aux, run, finish
from tests.test_openai_runtime import _reply
from tests.test_staged_harness_runtime import TwoStage, report


class FinalReview(TwoStage):
    def __init__(self, accepted):
        super().__init__()
        self.schedule = EventSchedule()
        self.finish_requested = False
        self.pending = None
        self.accepted = accepted

    def completion_pending(self):
        return self.finish_requested

    def maintenance_plan(self, **budgets):
        return self.schedule.decide(sequence=0, epoch=0, gap=None, important=False, error=False,
            finish=self.finish_requested, **budgets)

    def execute_finish(self, args, end):
        if args['status'] != 'success':
            return end(args)
        self.pending = (args, end)
        self.finish_requested = True
        return ArmResult({'completion_review_pending': True})

    def before_request(self, call):
        assert self.finish_requested
        first = call('pos_belief', 'Read the current evidence', {})
        second = call('pos_sentinel', 'Independently check completion', {}) if first is not None else None
        self.finish_requested = False
        if second is not None and self.accepted:
            args, end = self.pending
            end(args)
        return ''


@pytest.mark.parametrize('remaining', [30., 18.])
@pytest.mark.parametrize('accepted', [True, False])
@pytest.mark.parametrize('reliability', [True, False])
def test_late_finish_runs_both_stages_without_exceeding_budget(robo, tmp_path, monkeypatch, remaining, accepted, reliability):
    clock, harness, caps = Clock(), FinalReview(accepted), []
    if reliability:
        harness.call_reliability = CallReliability()
    review = harness.before_request
    def with_setup(call):
        clock.advance(.01)
        return review(call)
    harness.before_request = with_setup
    planners = 0

    def transport(url, body, timeout):
        nonlocal planners
        if is_aux(body):
            caps.append(timeout)
            clock.advance(min(3., timeout))
            return 200, report()
        planners += 1
        if planners == 1:
            clock.advance(300-remaining)
            return 200, _reply([('done','finish',{'status':'success','summary':'Observed completion'})])
        clock.advance(1.)
        return 200, finish()

    result, events = run(robo, tmp_path, monkeypatch, transport, clock, harness,
        budget_s=300, request_timeout_s=300, auxiliary_budget_s=60,
        auxiliary_stage_budget_s=30, auxiliary_round_budget_s=60, planner_reserve_s=30,
        max_requests=3 if accepted else 4)
    assert len(caps) == 2
    assert all(0 < cap <= remaining/2 for cap in caps)
    assert planners == (1 if accepted else 2)
    assert result['status'] == 'completed'
    assert result['auxiliary_wall_s'] <= remaining
    assert clock.now <= 300
    assert any(e['type'] == 'completion_resolved_after_review' for e in events) == accepted


def test_short_remaining_time_does_not_start_an_unrequested_review():
    schedule = EventSchedule()
    plan = schedule.decide(sequence=0, epoch=0, gap=None, important=False, error=False,
        finish=False, remaining=18, total=300, spent=0, auxiliary=60, round_limit=60, minimum=60)
    assert not plan['due']


@pytest.mark.parametrize('remaining,spent', [(18.,0.), (450.,45.), (500.,0.)])
@pytest.mark.parametrize('verdict,accepted', [('satisfied',True), ('unknown',True), ('satisfied',False)])
def test_real_completion_review_with_long_advice_and_limited_budget(
        robo, tmp_path, monkeypatch, remaining, spent, verdict, accepted):
    import copy
    import io
    import json
    from PIL import Image
    from pyrualean import openai_runtime
    from pyrualean.arms import ArmToolkit
    from pyrualean.progress_lite import ProgressLiteHarness
    from tests.test_pos_harness import belief, audit

    clock = Clock()
    monkeypatch.setattr(openai_runtime.time, 'perf_counter', lambda: clock.now)
    kit = ArmToolkit(robo, arm='cells', workspace=tmp_path/'workspace',
                     images='on-demand', feedback='pure')
    png = io.BytesIO()
    Image.new('RGB',(2,2)).save(png,format='PNG')
    h = ProgressLiteHarness(kit, {'kind':'pos_progress_lite','repair_attempts':0},
                           'Verify the observed outcome', {'cam_head':png.getvalue()})
    kit.general_harness = h
    candidate = belief()
    candidate.update(epistemic=[],achievement=[],active_gap=None)
    review = {**audit(None,accepted=accepted),
        'completion':{'status':verdict,'evidence':['obs-0-image-0'],'reason':'Current outcome image'},
        'directive':{'goal_id':None,'mode':'complete','next_step':'Observed outcome. '*80,
                     'decision_critical_missing':None,'why_change':'Review evidence. '*80}}
    caps, planners = [], []
    prior_calls = 2 if spent else 0

    def transport(url, body, timeout):
        if is_aux(body):
            caps.append(timeout)
            initial = len(caps)<=prior_calls
            clock.advance(spent/2 if initial else min(2.,timeout))
            content=body['messages'][1]['content']
            text=content if isinstance(content,str) else next(p['text'] for p in content if p['type']=='text')
            delivered=json.loads(text.split('\nAttached image labels')[0])['evidence_delivery']['attached_image_ids']
            payload = copy.deepcopy(candidate if len(caps)%2 else review)
            if not len(caps)%2:
                payload['completion']['evidence']=delivered
            if initial and len(caps)==2:
                payload.update(accepted=False,issues=['Outcome not yet confirmed'])
            return 200, _reply([('report','submit_harness_state',{'payload':payload})])
        planners.append(body)
        if len(planners)==1:
            clock.advance(600-remaining-spent)
        if len(planners)<=1+bool(spent):
            calls=[('done','finish',{'status':'success','summary':'Observed completion'})]
            if spent and len(planners)==2:
                calls.insert(0,('observe','python',{'code':"robo.show('agentview')"}))
            return 200, _reply(calls)
        return 200, finish()

    result = openai_runtime.run_openai_agent('Verify the observed outcome', [], kit,
        model='offline',base_url='http://unused',api_key=None,out_dir=tmp_path/'episode',
        budget_s=600,request_timeout_s=600,transport=transport,sleep=clock.advance,
        auxiliary_budget_s=60,auxiliary_round_budget_s=60,auxiliary_stage_budget_s=30,
        planner_reserve_s=30,max_requests=4+3*bool(spent),max_turns=5)
    success = verdict=='satisfied' and accepted
    assert len(caps)==2+prior_calls
    assert all(0 < c <= min(remaining,60-spent)/2 for c in caps[prior_calls:])
    assert kit.finish['status']==('success' if success else 'stuck')
    assert len(planners)==(1 if success else 2)+bool(spent)
    assert result['auxiliary_wall_s']<=60 and clock.now<=600
    assert len(review['directive']['next_step'])>400  # Raw response is preserved.
