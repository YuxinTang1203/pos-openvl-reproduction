from functools import wraps
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean.arms import ArmResult
from pyrualean import interaction_recovery as recovery, interaction_perception as perception
from pyrualean.hosts import robodojo_kinematics as kin


@pytest.mark.parametrize('enabled,identity,expected',[(True,'instance-1',True),(False,'instance-1',False),(True,None,False)])
def test_bound_temporal_observer_captures_ordinary_open_hand_approach(monkeypatch,enabled,identity,expected):
    captured=[];native=[]
    def move_to(xyz,arm='left',gripper=-1):
        native.append((xyz,arm,gripper))
        return SimpleNamespace(steps_used=3)
    def capture(arm,original,args,kwargs,**options):
        captured.append(arm)
        return original(*args,**kwargs),[]
    percept=SimpleNamespace(primitives=SimpleNamespace(temporal_tracking=enabled,active_instance_id=identity),
        before=lambda *args:None,after=lambda *args,**kwargs:None,capture_move=capture,
        take_reports=lambda:[])
    monkeypatch.setattr(recovery,'InteractionPerception',lambda *args:percept)
    robo=SimpleNamespace(OPEN=-1,CLOSE=1,move_to=move_to,set_gripper=lambda arm,gripper:None,
        _ledger=SimpleNamespace(records=[]))
    controller=recovery.InteractionRecovery(SimpleNamespace(robo=robo,_cell_index=0),None)
    controller.running=True
    result=robo.move_to([.1,.2,.8])
    assert result.steps_used==3
    assert native==[([.1,.2,.8],'left',-1)]
    assert captured==(['left'] if expected else [])


@pytest.mark.parametrize('step',[20,21])
def test_comparison_images_keep_capture_time_after_later_motion(step):
    controller=recovery.InteractionRecovery.__new__(recovery.InteractionRecovery)
    controller.loop=None;controller.operation_assistance=True
    frames=[('cam_head.before_close_10.png',b'before',{'phase':'before_close','native_step':10}),
            ('cam_head.after_lift_20.png',b'after',{'phase':'after_lift','native_step':20})]
    controller.perception=SimpleNamespace(take_reports=lambda:[],take_review_images=lambda:frames,
        primitives=SimpleNamespace(env=SimpleNamespace(get_status=lambda:{'step':step})))
    native=ArmResult({'images':['old.png'],'visual_images':[{'old':True}]},[b'old'])
    result=controller.execute(lambda *a,**k:native,'',{})
    assert result.images==[b'before',b'after',b'old']
    sources=result.result['image_provenance']
    assert not sources['cam_head.before_close_10.png']['current_at_delivery']
    assert sources['cam_head.after_lift_20.png']['current_at_delivery']==(step==20)
    assert result.result['visual_images']==[None,None,{'old':True}]


def test_operation_assistance_keeps_unknown_lift_in_diagnostics_only():
    controller = recovery.InteractionRecovery.__new__(recovery.InteractionRecovery)
    controller.operation_assistance = True
    controller.loop = None
    controller.perception = SimpleNamespace(take_reports=lambda: [{'status':'unknown'}])
    native = ArmResult({'value':'native result'})
    assert controller.execute(lambda *a, **kw: native, '', {}) is native
    assert native.result == {'value':'native result'}
    assert controller.latest is None


def test_operation_assistance_delivers_existing_confirmed_motion_without_a_new_gate():
    controller = recovery.InteractionRecovery.__new__(recovery.InteractionRecovery)
    controller.operation_assistance = True
    controller.loop = None
    confirmed = {'status':'confirmed','target':'bound instance','selected_motion':{'status':'confirmed','seed_points':12}}
    controller.perception = SimpleNamespace(take_reports=lambda: [confirmed, {'status':'unknown'}])
    native = ArmResult({'value':'native result'})
    assert controller.execute(lambda *a, **kw: native, '', {}) is native
    assert native.result == {'value':'native result','interaction_perception':[confirmed]}
    assert controller.latest is None and not controller.pending


def test_instance_handoff_labels_prediction_and_drops_released_identity():
    controller = recovery.InteractionRecovery.__new__(recovery.InteractionRecovery)
    record={'holder':'left','prediction':{'center_xyz':np.array([.1,.2,.9]),'kind':'held_prediction','source_frame':'f1'},
            'shape':{'height_m':None}}
    controller.perception=SimpleNamespace(
        carried={'left':SimpleNamespace(target=SimpleNamespace(instance_id='i1',query='selected'))},
        primitives=SimpleNamespace(instance_geometry=SimpleNamespace(records={'i1':record})))
    handoff=controller.instance_handoff()
    assert handoff[0]['pose_source']=='held_prediction'
    assert handoff[0]['shape_prior']['height_m'] is None
    assert handoff[0]['center_xyz_m']==[.1,.2,.9]
    record['holder']=None
    assert controller.instance_handoff()==[]


def test_initial_observation_delivers_bound_interaction_before_motion():
    controller = recovery.InteractionRecovery.__new__(recovery.InteractionRecovery)
    controller.perception = SimpleNamespace(take_reports=lambda: [])
    calls = []
    loop = SimpleNamespace(current=None, last_prepare_step=None,
                           prepare=lambda: calls.append('prepare'),
                           take_reports=lambda: [{'reason': 'prepared', 'target': 'selected'}])
    controller.loop = loop
    result = controller.execute(lambda *a, **k: (calls.append('observe'), ArmResult({}))[1], '', {})
    assert calls == ['observe', 'prepare']
    assert result.result['interaction_loop'][0]['reason'] == 'prepared'


@pytest.mark.parametrize('exception,is_pause', [('pyrualean.interaction_loop.InteractionPending: review identity', True),
                                               ('ValueError: actual programming error', False)])
def test_interaction_pause_is_not_reported_as_programming_error(exception, is_pause):
    controller = recovery.InteractionRecovery.__new__(recovery.InteractionRecovery)
    controller.perception = SimpleNamespace(take_reports=lambda: [])
    controller.loop = SimpleNamespace(current=object(), take_reports=lambda: [])
    result = controller.execute(lambda *a, **k: ArmResult({'exception': exception}), '', {})
    assert ('exception' in result.result) is not is_pause
    if is_pause:
        assert result.result['interaction_pending']['remaining_code_executed'] is False


def test_recovery_preserves_precision_motion_arguments(monkeypatch):
    observations = []

    def native_move(xyz, arm="right", gripper=0):
        return object()

    @wraps(native_move)
    def precise_move(xyz, arm="right", gripper=0, operation=None, part=None):
        observations.append((arm, gripper, operation, part))
        return native_move(xyz, arm, gripper)

    perception = SimpleNamespace(before=lambda *args: None, after=lambda *args: None,
                                 take_reports=lambda: [])
    monkeypatch.setattr(recovery, "InteractionPerception", lambda *args: perception)
    robo = SimpleNamespace(move_to=precise_move, set_gripper=lambda arm, gripper: None,
                           _ledger=SimpleNamespace(records=[]))
    controller = recovery.InteractionRecovery(SimpleNamespace(robo=robo), None)

    def run_cell(_):
        robo.move_to([0., 0., .8], "left", operation="grasp", part="p3")
        return ArmResult({})

    controller.execute(run_cell, "", {})
    assert observations == [("left", 0, "grasp", "p3")]


def test_controller_pauses_close_after_refused_approach_without_owning_task(monkeypatch):
    class NoObjects:
        def __init__(self, *_):
            pass

        def before(self, *args):
            return None

        def after(self, *args):
            return None

        def take_reports(self):
            return []

    monkeypatch.setattr(recovery, "InteractionPerception", NoObjects)
    records = []
    performed = []

    def move_to(xyz, arm="right", gripper=0):
        records.append(SimpleNamespace(index=4, tool="move_pose", stateful=True, error=None,
                                       kwargs={"arm": arm}, summary={"ik_error": "no solution", "steps_used": 0}))
        performed.append("move")
        return object()

    def set_gripper(arm, gripper):
        performed.append("grip")

    robo = SimpleNamespace(CLOSE=1, OPEN=-1, move_to=move_to, set_gripper=set_gripper,
                           _ledger=SimpleNamespace(records=records))
    kit = SimpleNamespace(robo=robo, _cell_index=1)
    phases = SimpleNamespace(event=lambda *a, **kw: None)
    controller = recovery.InteractionRecovery(kit, phases)

    def run_cell(code):
        try:
            robo.move_to([0., 0., .8])
            robo.set_gripper("right", 1)
        except recovery.InteractionReviewRequired as exc:
            return ArmResult({"exception": str(exc)})
        raise AssertionError("Dependent close should have paused")

    result = controller.execute(run_cell, "", {"goal": "runtime-grounded-target", "phase": "grasp"})
    assert performed == ["move"]
    assert result.result["interaction_recovery"]["next"] == "preview_alternative"
    # New cells can deliberately recover or release.
    controller.execute(lambda code: (robo.set_gripper("right", -1), ArmResult({}))[1], "", {})
    assert performed == ["move", "grip"]


@pytest.mark.parametrize("inline", [False, True])
def test_lift_reports_the_selected_instance_and_not_gripper_state(monkeypatch, inline):
    engine = perception.InteractionPerception.__new__(perception.InteractionPerception)
    quat = kin.quat_wxyz(np.eye(3))
    initial = SimpleNamespace(tcp_pos=[0., -.1, .81], eef_quat=quat, gripper=1.)
    after = SimpleNamespace(tcp_pos=[0., -.1, .865], eef_quat=quat, gripper=.6)
    target = SimpleNamespace(center=(0., -.1, .81), query="runtime-selected object", step=7)
    engine.targets = [(target, "initial RGB")]
    engine.commands = {}
    engine.closed = {}
    engine.closure_frames = {}
    engine.carried = {}
    engine.reports = []
    hand = [initial]
    engine.robo = SimpleNamespace(CLOSE=1, OPEN=-1, state=lambda: SimpleNamespace(arm=lambda arm: hand[0]))
    engine.primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: {"step": 8}))
    engine.phases = SimpleNamespace(event=lambda *a, **kw: None)
    monkeypatch.setattr(perception.tools, "_obs", lambda _: "preclose RGB")

    def verify(prim, observed, preclose, delta, holding, arm, staging, *, rotation, start_tcp):
        assert observed is target and preclose == "preclose RGB" and staging == "initial RGB"
        assert holding and np.isclose(delta[2], .055)
        np.testing.assert_allclose(rotation, np.eye(3))
        np.testing.assert_allclose(start_tcp, initial.tcp_pos)
        return {"status": "stationary"}

    monkeypatch.setattr(perception.sam3_grasp, "verify_lift", verify)
    if inline:
        context = engine.before("move_to", "right", 1)
        hand[0] = after
        result = engine.after("move_to", "right", 1, SimpleNamespace(truncated=False, steps_used=4), context)
    else:
        context = engine.before("set_gripper", "right", 1)
        engine.after("set_gripper", "right", 1, SimpleNamespace(truncated=False, holding=True, steps_used=2),
                     context)
        hand[0] = after
        result = engine.after("move_to", "right", 0, SimpleNamespace(truncated=False, steps_used=3), None)
    assert result["status"] == "stationary"
    assert engine.take_reports() == [result]


def test_motion_close_is_tracked_once_and_ambiguity_is_visible(monkeypatch):
    engine = perception.InteractionPerception.__new__(perception.InteractionPerception)
    engine.targets = [(SimpleNamespace(center=(x, 0., .8), step=i, query=query), {})
                      for i, (x, query) in enumerate(((-.01, "first"), (.01, "second")))]
    engine.commands, engine.closed, engine.reports = {}, {}, []
    engine.closure_frames = {}
    engine.carried = {}
    hand = SimpleNamespace(tcp_pos=[0., 0., .81], gripper=1.)
    engine.robo = SimpleNamespace(CLOSE=1, OPEN=-1, state=lambda: SimpleNamespace(arm=lambda arm: hand))
    engine.primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: {"step": 10}))
    engine.phases = SimpleNamespace(event=lambda *a, **kw: None)
    monkeypatch.setattr(perception.tools, "_obs", lambda _: {})
    monkeypatch.setattr(perception.sam3_grasp, "observe", lambda *_: (_ for _ in ()).throw(
        AssertionError("Different query bindings must not be resolved by recency")))

    refused = SimpleNamespace(truncated=False, steps_used=0)
    moved = SimpleNamespace(truncated=False, steps_used=4)
    engine.after("move_to", "left", 1, refused, engine.before("move_to", "left", 1))
    assert not engine.closed and not engine.commands
    engine.after("move_to", "left", 1, moved, engine.before("move_to", "left", 1))
    assert engine.before("move_to", "left", 1) is None
    hand = SimpleNamespace(tcp_pos=[0., 0., .86], gripper=.25)
    result = engine.after("move_to", "left", 1, moved, None)
    assert result["status"] == "unknown"
    assert result["evidence"]["reason"] == "ambiguous_target_at_close"
    assert result["closure"] == "move_to" and result["gripper_holding"]
    assert engine.after("move_to", "left", 1, moved, None) is None


def test_rebinding_requires_fresh_support_and_preserves_distinct_instances(monkeypatch):
    engine = perception.InteractionPerception.__new__(perception.InteractionPerception)
    engine.primitives = object()
    first_mask = np.zeros((6, 6), dtype=bool)
    first_mask[:3, :3] = True
    recent_mask = np.zeros_like(first_mask)
    recent_mask[3:, 3:] = True
    first = SimpleNamespace(step=7, query="small object", surface=first_mask)
    recent = SimpleNamespace(step=10, query="small object", surface=recent_mask)
    pair = [(first, {}), (recent, {})]
    robot = np.zeros_like(first_mask)
    monkeypatch.setattr(perception.sam3_grasp, "expected_region", lambda view, surface, robot: surface)
    masks = [recent_mask]
    monkeypatch.setattr(perception.sam3_grasp, "observe", lambda *_: (None, masks, robot))
    assert engine.confirm_recent_binding(pair, {}, "left") is pair[1]
    masks.append(first_mask)
    assert engine.confirm_recent_binding(pair, {}, "left") is None
    masks[:] = [first_mask]
    assert engine.confirm_recent_binding(pair, {}, "left") is None


@pytest.mark.parametrize("holder_drift,accepted", [(0., True), (.012, False)])
def test_active_view_observes_with_idle_arm_then_restores(monkeypatch, holder_drift, accepted):
    controller = recovery.InteractionRecovery.__new__(recovery.InteractionRecovery)
    quat = kin.quat_wxyz(np.eye(3))
    holder = SimpleNamespace(tcp_pos=[0., -.1, .865], gripper=.35,
                             eef_quat=quat, joints=[0.] * 6)
    idle = SimpleNamespace(tcp_pos=[-.2, -.05, .93], pitch=15., yaw=12., roll=0.,
                           gripper=1., joints=[0.] * 6)
    steps = [50]
    env = SimpleNamespace(get_status=lambda: {"step": steps[0], "step_limit": 200})
    primitives = SimpleNamespace(env=env)
    state = SimpleNamespace(truncated=False, arm=lambda a: holder if a == "right" else idle)
    controller.robo = SimpleNamespace(state=lambda: state, _backend=SimpleNamespace(
        toolkit=SimpleNamespace(_primitives=primitives)))
    controller.active_lift_views = 0
    controller.scene = None
    pose = ([-.11, -.10, 1.03], 70., 0.)
    moved = []

    def choose(arm, observer, holder_arm, hand, seed, *, score_view, step_budget, near_views):
        assert arm == "left" and observer is idle and holder_arm == "right" and hand is holder
        assert step_budget <= 52 and callable(score_view) and not near_views
        return pose

    def move(arm, xyz, pitch, yaw, roll):
        assert arm == "left" and pitch in (70., 15.)
        moved.append(xyz)
        steps[0] += 4
        if pitch == 15.:
            state.arm = lambda a: SimpleNamespace(**{**vars(holder),
              "tcp_pos": [holder_drift, -.1, .865]}) if a == "right" else idle
        return SimpleNamespace(reached=True, blocked=False, truncated=False)

    def read(primitives, target, obs, camera, rest, carried, holding, *, min_overlap, allow_occluded_carry):
        assert steps[0] == 54 and camera == "cam_left_wrist" and holding and min_overlap >= .5
        assert allow_occluded_carry
        return {"status": "confirmed"}

    controller.exact_move = move
    monkeypatch.setattr(recovery, "select_wrist_pose", choose)
    monkeypatch.setattr(recovery.tools, "_obs", lambda _: {})
    monkeypatch.setattr(recovery.sam3_grasp, "compare_lift_view", read)
    target = SimpleNamespace(surface=np.ones((20, 3)))
    report = controller.resolve_lift_view("right", target, target.surface + .04, True)
    assert moved == [pose[0], idle.tcp_pos]
    assert report["restored"] and report["accepted"] is accepted
    assert report["capture_step"] == 54 and report["native_steps"] == 8
