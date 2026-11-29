from types import SimpleNamespace
import pytest
from pyrualean import interaction_perception as module
from pyrualean.arms import ArmResult
from collections import deque
import copy
import json
from pathlib import Path


def test_missing_metric_geometry_can_reobserve_without_overriding_a_valid_native_result():
    import numpy as np
    sensor = module.InteractionPerception.__new__(module.InteractionPerception)
    sensor.primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: {'step':0}))
    sensor.targets = deque(maxlen=8)
    missing = SimpleNamespace(found=True, center_xyz=None, top_z=None)
    fresh = SimpleNamespace(found=True, center_xyz=(0,0,.8), top_z=None)
    returned = [missing]
    def native(query):
        sensor.primitives.selected_mask_observer({}, 'cam_head', np.ones((10,10), bool))
        return returned[0]
    sensor.robo = SimpleNamespace(locate=native)
    requests = []
    def reobserve(*args):
        requests.append(args)
        return fresh
    sensor.recover_localization = reobserve
    sensor.bind_localizer('locate', lambda query:query)
    assert sensor.robo.locate('selected') is fresh
    assert len(requests) == 1
    returned[0] = fresh
    assert sensor.robo.locate('selected') is fresh
    assert len(requests) == 1


def test_archived_success_and_negative_reports_are_shadow_only(monkeypatch):
    archive = Path(__file__).resolve().parents[2] / 'outputs/simple-pick54-v2-negatives/results.json'
    if not archive.exists():
        pytest.skip('Local replay archive not distributed with source')
    for row in json.loads(archive.read_text()):
        reports = copy.deepcopy(row['reports'])
        calls = []
        sensor = SimpleNamespace(before=lambda *a: None, after=lambda *a, **kw: None,
            take_reports=lambda: reports,
            capture_move=lambda arm, fn, args, kwargs: (fn(*args, **kwargs), []))
        monkeypatch.setattr(module, 'InteractionPerception', lambda *a: sensor)
        def grip(arm, gripper):
            calls.append(['close', arm, gripper])
            return 'native-close'
        def move(xyz, arm, gripper=0):
            calls.append(['lift', arm, gripper])
            return 'native-lift'
        robo = SimpleNamespace(move_to=move, set_gripper=grip)
        observer = module.PerceptionFeedback(SimpleNamespace(robo=robo), None)
        native = ArmResult({'native': 'unchanged', 'nested': {'values': [1, 2]}})
        before = copy.deepcopy(native.result)
        def execute(code):
            for kind, arm, gripper in row['calls']:
                if kind == 'close':
                    assert robo.set_gripper(arm, gripper) == 'native-close'
                else:
                    assert robo.move_to([0, 0, 0], arm, gripper) == 'native-lift'
            return native
        assert observer.execute(execute, '') is native
        assert native.result == before
        assert calls == row['calls']
        assert observer.latest == row['reports']
        if row['case'] in ('empty', 'wrong'):
            assert all(r['status'] != 'confirmed' for r in observer.latest)


@pytest.mark.parametrize('failure',[None,'before','after'])
def test_feedback_never_blocks_or_rewrites_native_actions(monkeypatch,failure):
    calls=[];reports=[];returned=object()
    def before(*args):
        if failure=='before':raise ValueError('no identity reference')
    def after(*args,**kwargs):
        if failure=='after':raise ValueError('no image evidence')
        reports.append({'status':'unknown'})
    sensor=SimpleNamespace(before=before,after=after,reports=reports,take_reports=lambda:list(reports),
        capture_move=lambda arm,fn,args,kwargs:(fn(*args,**kwargs),[]))
    monkeypatch.setattr(module,'InteractionPerception',lambda *args:sensor)
    def move(xyz,arm='right',gripper=0,operation=None):
        calls.append(('move',xyz,arm,gripper,operation));return returned
    def grip(arm,gripper):calls.append(('grip',arm,gripper));return returned
    robo=SimpleNamespace(move_to=move,set_gripper=grip)
    observer=module.PerceptionFeedback(SimpleNamespace(robo=robo),None)
    def cell(code):
        assert robo.move_to([.1,.2,.3],arm='left',operation='grasp') is returned
        assert robo.set_gripper('left',1) is returned
        return ArmResult({})
    result=observer.execute(cell,'')
    assert calls==[('move',[.1,.2,.3],'left',0,'grasp'),('grip','left',1)]
    assert result.result == {}
    assert observer.latest and not observer.running


def test_native_action_exception_is_not_swallowed(monkeypatch):
    sensor=SimpleNamespace(before=lambda *args:None,
        capture_move=lambda arm,fn,args,kwargs:(fn(*args,**kwargs),[]))
    monkeypatch.setattr(module,'InteractionPerception',lambda *args:sensor)
    def move(xyz,arm='right',gripper=0):raise RuntimeError('native failure')
    robo=SimpleNamespace(move_to=move,set_gripper=lambda arm,gripper:None)
    observer=module.PerceptionFeedback(SimpleNamespace(robo=robo),None)
    with pytest.raises(RuntimeError,match='native failure'):
        observer.execute(lambda code:robo.move_to([0,0,0]),'')
    assert not observer.running


@pytest.mark.parametrize('passive,conflict,expected',[('unknown',False,'confirmed'),('stationary',False,'stationary'),('unknown',True,'unknown')])
def test_bound_continuous_tracks_do_not_require_duplicate_text_detection(monkeypatch,passive,conflict,expected):
    sensor=module.InteractionPerception.__new__(module.InteractionPerception)
    target=SimpleNamespace(query='selected',step=0,center=(0,0,0))
    hand=SimpleNamespace(tcp_pos=[0,0,.06],eef_quat=[1,0,0,0],gripper=.4)
    start=SimpleNamespace(hand=SimpleNamespace(tcp_pos=[0,0,0],eef_quat=[1,0,0,0]),step=0,target=target,staging={},before={})
    sensor.robo=SimpleNamespace(OPEN=-1,state=lambda:SimpleNamespace(arm=lambda a:hand))
    sensor.primitives=SimpleNamespace(env=SimpleNamespace(get_status=lambda:{'step':2}))
    sensor.closed={'right':(start,True,'set_gripper')};sensor.closure_frames={};sensor.targets=deque();sensor.carried={};sensor.reports=[];sensor.active_view=None
    sensor.phases=SimpleNamespace(event=lambda *a,**k:None)
    monkeypatch.setattr(module.sam3_grasp,'verify_lift',lambda *a,**k:{'status':passive,'views':{}})
    monkeypatch.setattr(module,'selected_motion',lambda *a,**k:{'status':'confirmed','appearance':{'carry_appearance_conflict':conflict}})
    result=sensor.after('move_to','right',0,SimpleNamespace(truncated=False),None,trace=[{}])
    assert result['status']==expected
