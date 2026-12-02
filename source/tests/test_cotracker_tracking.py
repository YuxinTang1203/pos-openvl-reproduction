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
