from types import SimpleNamespace as NS
import numpy as np
import pytest

from pyrualean.interaction_perception import InteractionPerception


def test_selected_mask_starts_pixel_tracking_before_first_action(monkeypatch):
    from pyrualean.object_state import ObjectState
    from pyrualean import interaction_perception as module
    from pyrualean.hosts import robodojo_sight
    engine=object.__new__(InteractionPerception)
    memory=ObjectState()
    engine.primitives=NS(instance_geometry=memory)
    rgb=np.zeros((30,40,3),np.uint8)
    mask=np.zeros((30,40),bool);mask[8:22,12:28]=True
    robot=np.zeros_like(mask);robot[8:12]=True
    view=NS(pose=np.eye(4))
    monkeypatch.setattr(module.tools,'_view',lambda camera,state:view)
    monkeypatch.setattr(robodojo_sight,'robot_pixels',lambda *args,**kwargs:robot)
    obs=dict(image_state={},vision={'cam_left_wrist':{'color':rgb}})
    engine.retain_selection(NS(instance_id='selected'),obs,'cam_left_wrist',mask,7)
    assert engine.primitives.active_instance_id=='selected'
    reference=memory.reference_view('selected',8,'cam_left_wrist')
    np.testing.assert_array_equal(reference['mask'],mask & ~robot)
    anchors=memory.records['selected']['tracked_anchors']['cam_left_wrist']
    assert anchors['step']==7 and len(anchors['pixels_rc'])>0
    assert np.isnan(anchors['xyz_reference_m']).all()  # A mask does not measure depth.
    rgb[:]=255;mask[:]=False
    assert not reference['rgb'].any() and reference['mask'].any()


def test_selection_without_an_instance_id_cannot_start_tracking():
    from pyrualean.object_state import ObjectState
    engine=object.__new__(InteractionPerception)
    engine.primitives=NS(instance_geometry=ObjectState())
    engine.retain_selection(NS(instance_id=None),{},'cam_head',None,0)
    assert not hasattr(engine.primitives,'active_instance_id')


@pytest.mark.parametrize('enabled,identity,expected',[(True,'selected',1),(False,'selected',0),(True,None,0)])
def test_native_internal_moves_keep_the_same_contract_and_are_observed(enabled,identity,expected):
    engine=object.__new__(InteractionPerception)
    engine.primitives=NS(temporal_tracking=enabled,active_instance_id=identity)
    native=[];captured=[];receipt=object();builder=object()
    def action(tool,params,build):
        native.append((tool,params,build));return receipt
    engine.robo=NS(_stateful=action)
    def capture(arm,original,args,kwargs,**options):
        captured.append((arm,options));return original(*args,**kwargs),[]
    engine.capture_move=capture
    engine.bind_native_observer()
    params=dict(arm='left',xyz=[0.,0.,1.],gripper=-1)
    assert engine.robo._stateful('move_pose',params,builder) is receipt
    assert native==[('move_pose',params,builder)] and len(captured)==expected


def test_public_and_native_wrappers_do_not_track_the_same_action_twice(monkeypatch):
    from pyrualean import continuous_observation
    engine=object.__new__(InteractionPerception);step=[0];seen=[]
    engine.primitives=NS(temporal_tracking=True,active_instance_id='selected',
                         env=NS(get_status=lambda:dict(step=step[0])))
    monkeypatch.setattr(continuous_observation,'update_tracks',
        lambda primitives,frames,**kwargs:seen.append([f['native_step'] for f in frames]) or [])
    def action(tool,params,build):
        for _ in range(3):
            step[0]+=1
            engine.primitives.contact_frame(dict(image_state={'left_ee_joint_state':[1.]},
                vision={'cam_head':{'color':np.zeros((3,4,3),np.uint8)}}))
        return 'receipt'
    engine.robo=NS(_stateful=action);engine.bind_native_observer()
    def public_move():return engine.robo._stateful('move_pose',dict(arm='left',gripper=-1),None)
    receipt,_=engine.capture_move('left',public_move,(),{})
    assert receipt=='receipt' and seen==[[1,2,3]] and not engine._capturing


@pytest.mark.parametrize('length', [20, 80])
def test_motion_capture_preserves_contiguous_synchronized_cameras_and_restores_hook(length):
    index = [0]
    original_calls = []
    original = lambda obs: original_calls.append(index[0])
    engine = object.__new__(InteractionPerception)
    engine.primitives = NS(contact_frame=original, env=NS(get_status=lambda: {'step': index[0]}))
    shared = np.zeros((3, 4, 3), np.uint8)
    state = {'left_ee_pose': [0.]}
    def move():
        for i in range(length):
            index[0] = i
            shared[:] = i
            state['left_ee_pose'][0] = float(i)
            engine.primitives.contact_frame(dict(image_state=state, state={'wrong': 1},
                vision={'cam_head': {'color': shared}, 'cam_left_wrist': {'color': shared}},
                image_timestamp=i/20))
        shared[:] = 255
        state['left_ee_pose'][0] = 999
        return 'original result'
    result, frames = engine.capture_move('left', move, (), {})
    assert result == 'original result'
    expected = list(range(max(0, length-63), length))
    assert [f['native_step'] for f in frames] == expected
    for i, frame in zip(expected, frames):
        assert set(frame['vision']) == {'cam_head', 'cam_left_wrist'}
        assert frame['image_state']['left_ee_pose'] == [float(i)]
        assert frame['image_timestamp'] == i/20
        for image in frame['vision'].values():
            assert np.all(image['color'] == i)
    assert original_calls == list(range(length))
    assert engine.primitives.contact_frame is original


def test_move_exception_preserves_original_hook():
    engine = object.__new__(InteractionPerception)
    engine.primitives = NS(contact_frame=lambda obs: None)
    previous = engine.primitives.contact_frame
    def move():
        raise RuntimeError('native action error')
    with pytest.raises(RuntimeError, match='native action error'):
        engine.capture_move('right', move, (), {})
    assert engine.primitives.contact_frame is previous
    assert not engine._capturing


@pytest.mark.parametrize('openings,expected', [([1.,1.],True),([1.,.3],False),([.3,.3],False)])
def test_keep_command_uses_captured_opening_for_static_tracking(monkeypatch,openings,expected):
    from pyrualean import continuous_observation
    calls=[]
    monkeypatch.setattr(continuous_observation,'update_tracks',
        lambda primitives,frames,**kwargs:calls.append(kwargs) or [])
    engine=object.__new__(InteractionPerception)
    step=[0]
    engine.primitives=NS(temporal_tracking=True,env=NS(get_status=lambda:dict(step=step[0])))
    def move():
        for opening in openings:
            step[0]+=1
            engine.primitives.contact_frame(dict(image_state={'left_ee_joint_state':[opening]},
                vision={'cam_left_wrist':{'color':np.zeros((3,4,3),np.uint8)}}))
        return 'native result'
    result,_=engine.capture_move('left',move,(),{},gripper=0)
    assert result=='native result'
    assert calls==[{'open_hand':expected}]
