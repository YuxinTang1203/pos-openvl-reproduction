import numpy as np
import pytest
from pyrualean import lift_tracking
from pyrualean.cotracker_tracking import track_clip
from pyrualean.hosts.robodojo_sight import View


def clip(stationary=False):
    seeds = np.array([[[x, y]] for x in (30, 60, 90) for y in (30, 60, 90)], np.float32)
    camera = np.eye(4); camera[2, 3] = 1.2
    view = View([[300, 0, 100], [0, 300, 100], [0, 0, 1]], camera, (200, 200))
    xy, _ = view.on_plane(seeds[:, 0, 1], seeds[:, 0, 0], .8)
    world = np.c_[xy, np.full(len(xy), .8)]
    poses, tracks = [], []
    for i in range(5):
        pose = np.eye(4); pose[:3, 3] = [i * .02, 0, i * .02]
        poses.append(pose)
        rows, cols, _ = view.project(world if stationary else world + pose[:3, 3])
        tracks.append(np.c_[cols, rows])
    return [view] * 5, [np.zeros((200, 200), np.uint8)] * 5, poses, seeds, np.array(tracks)


@pytest.mark.parametrize('stationary,expected', [(False, 'confirmed'), (True, 'stationary')])
def test_measured_tracks_distinguish_carry_from_rest(stationary, expected):
    views, images, poses, seeds, tracks = clip(stationary)
    result = lift_tracking.point_motion(views, images, poses, seeds, .8,
                                        tracks=tracks, visibility=np.ones(tracks.shape[:2], bool))
    assert result['status'] == expected


def test_occluded_predictions_cannot_confirm_even_if_they_follow_gripper():
    views, images, poses, seeds, tracks = clip()
    visible = np.ones(tracks.shape[:2], bool); visible[2] = False
    result = lift_tracking.point_motion(views, images, poses, seeds, .8,
                                        tracks=tracks, visibility=visible)
    assert result['status'] == 'unknown'
    assert result['surviving_points'] == 0


def test_clip_limits_fail_before_loading_optional_model():
    with pytest.raises(ValueError):
        track_clip(np.zeros((65, 8, 8, 3), np.uint8), [[2, 2]])
    with pytest.raises(ValueError):
        track_clip(np.zeros((4, 8, 8, 3), np.uint8), [[20, 2]])


def test_experiment_uses_head_camera_but_default_stays_wrist(monkeypatch):
    monkeypatch.delenv('PYRUA_LIFT_TRACKER', raising=False)
    assert lift_tracking.selected_motion(None, None, 'left', [])['camera'] == 'cam_left_wrist'
    monkeypatch.setenv('PYRUA_LIFT_TRACKER', 'cotracker3')
    result = lift_tracking.selected_motion(None, None, 'left', [])
    assert result['camera'] == 'cam_head' and result['tracker'] == 'cotracker3'


@pytest.mark.parametrize('backend,camera,limit', [('lk', 'cam_left_wrist', 12), ('cotracker3', 'cam_head', 65)])
def test_motion_hook_captures_selected_camera_and_restores_previous_callback(monkeypatch, backend, camera, limit):
    from types import SimpleNamespace
    from pyrualean.interaction_perception import InteractionPerception
    monkeypatch.setenv('PYRUA_LIFT_TRACKER', backend)
    calls = []
    prior = lambda obs: calls.append(obs)
    primitives = SimpleNamespace(contact_frame=prior)
    instance = object.__new__(InteractionPerception)
    instance.primitives = primitives
    image = np.zeros((8, 8, 3), np.uint8)
    def move():
        for i in range(70):
            image[:] = i
            primitives.contact_frame({'image_state': {}, 'vision': {camera: {'color': image}}})
        return 'done'
    result, frames = instance.capture_move('left', move, (), {})
    assert result == 'done' and len(frames) == limit and len(calls) == 70
    assert primitives.contact_frame is prior and camera in frames[0]['vision']
    if backend == 'cotracker3':
        assert frames[0]['vision'][camera]['color'][0, 0, 0] == 0  # no reused buffer


def test_auto_view_uses_only_preclose_seed_support(monkeypatch):
    from types import SimpleNamespace
    from pyrualean import preclose_tracking, sam3_grasp
    first={'vision':{c:{'color':np.full((8,8,3),i,np.uint8)}
                     for i,c in enumerate(('cam_head','cam_left_wrist','cam_right_wrist'))}}
    calls=[]
    def observe(p,obs,c,q):
        assert obs is first
        calls.append(c)
        return object(),[np.ones((8,8),bool)],np.zeros((8,8),bool)
    monkeypatch.setattr(sam3_grasp,'observe',observe)
    monkeypatch.setattr(sam3_grasp,'expected_region',lambda *a:np.ones((8,8),bool))
    def seeds(rgb,*a):
        count=(0,30,10)[int(rgb[0,0,0])]
        return (None if count==0 else np.zeros((count,1,2))),dict(seed_points=count)
    monkeypatch.setattr(preclose_tracking,'seed_current_target',seeds)
    selected,report=lift_tracking.choose_preclose_view(None,SimpleNamespace(query='target',surface=None),'left',first)
    assert selected=='cam_left_wrist' and len(calls)==3
    assert report['criterion']=='maximum uniquely-associated preclose seed count'


def test_explicit_camera_overrides_auto_selection(monkeypatch):
    monkeypatch.setenv('PYRUA_LIFT_VIEW','auto')
    monkeypatch.setattr(lift_tracking,'choose_preclose_view',lambda *a:pytest.fail('explicit camera must bypass selector'))
    monkeypatch.setattr(lift_tracking,'_selected_motion_camera',lambda *a,**k:dict(camera=k['camera']))
    assert lift_tracking.selected_motion(None,object(),'left',[object()],camera='cam_head')['camera']=='cam_head'


def test_auto_capture_preserves_all_three_views_and_copies_buffers(monkeypatch):
    from types import SimpleNamespace
    from pyrualean.interaction_perception import InteractionPerception
    monkeypatch.setenv('PYRUA_LIFT_VIEW','auto')
    monkeypatch.setenv('PYRUA_LIFT_TRACKER','lk')
    instance=object.__new__(InteractionPerception);instance.primitives=SimpleNamespace(contact_frame=None)
    arrays={c:np.full((8,8,3),i,np.uint8) for i,c in enumerate(('cam_head','cam_left_wrist','cam_right_wrist'))}
    def move():
        instance.primitives.contact_frame(dict(state={},vision={c:dict(color=x) for c,x in arrays.items()}))
        for x in arrays.values():x[:]=99
    _,frames=instance.capture_move('left',move,(),{})
    assert len(frames)==1 and set(frames[0]['vision'])==set(arrays)
    assert [frames[0]['vision'][c]['color'][0,0,0] for c in arrays]==[0,1,2]
    assert instance.primitives.contact_frame is None


def test_auto_lk_rejects_missing_middle_camera_pose(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv('PYRUA_LIFT_VIEW','auto');monkeypatch.setenv('PYRUA_LIFT_TRACKER','lk')
    obs=[dict(state={'left_arm_joint_state':np.zeros(6),'valid':i!=1},
              vision={'cam_head':dict(color=np.zeros((16,16,3),np.uint8))}) for i in range(3)]
    monkeypatch.setattr(lift_tracking.tools,'_view',lambda camera,state:object() if state['valid'] else None)
    r=lift_tracking.selected_motion(None,None,'left',obs,camera='cam_head')
    assert r['status']=='unknown' and r['reason']=='missing_clip_frame'
