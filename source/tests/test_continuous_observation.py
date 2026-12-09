from types import SimpleNamespace as NS
import numpy as np
import pytest

from pyrualean.continuous_observation import update_tracks
from pyrualean.object_state import ObjectState
from tests.test_temporal_geometry import scene


def test_current_robot_occlusion_overrides_tracker_visible_flag(monkeypatch):
    from pyrualean.continuous_observation import current_visibility
    from pyrualean.hosts import robodojo_sight
    view=NS(shape=(20,30))
    state={arm+suffix:[] for arm in ('left','right') for suffix in
           ('_arm_joint_state','_ee_pose','_ee_joint_state')}
    mask=np.zeros(view.shape,bool);mask[4,5]=True
    monkeypatch.setattr(robodojo_sight,'robot_pixels',lambda *args,**kwargs:mask)
    visible,checked=current_visibility(view,'cam_left_wrist',state,
        [[4,5],[8,9],[-1,3],[21,3],[np.nan,4]],np.ones(5,bool))
    assert checked and visible.tolist()==[False,True,False,False,False]


def setup(monkeypatch):
    from pyrualean.continuous_observation import tools
    view, xyz, moved_rc, moved_xyz = scene()
    r, c, _ = view.project(xyz)
    source_rc = np.c_[r, c]
    rgb = np.zeros((480, 640, 3), np.uint8)
    memory = ObjectState()
    points = [dict(status='ok', geometry_kind='point', xyz_m=p.tolist(), cameras=['cam_head','other'],
                   source_rc=q.tolist(), target_rc=q.tolist()) for p,q in zip(xyz,source_rc)]
    memory.retain_anchors('selected', {'constraints':points}, {'cam_head':{'rgb':rgb}}, 10, 'reference')
    primitives = NS(instance_geometry=memory, active_instance_id='selected', temporal_device='cpu')
    monkeypatch.setattr(tools, '_view', lambda camera, state: view)
    def frame(step):
        return dict(native_step=step, image_state={}, vision={'cam_head': {'color': rgb}})
    return primitives, frame, moved_rc, moved_xyz


def test_tracks_keep_anchor_identity_and_write_measured_points_into_one_state(monkeypatch):
    primitives, frame, rc, expected = setup(monkeypatch)
    obj = primitives.instance_geometry.records['selected']
    identities = list(obj['tracked_anchors']['cam_head']['ids'])
    # The store may deduplicate very close source queries.
    indices = [int(i.rsplit(':',1)[1]) for i in identities]
    calls = []
    def tracker(video, seeds, **kwargs):
        calls.append((len(video), seeds.copy()))
        active = np.array(indices)[obj['tracked_anchors']['cam_head']['visible']]
        xy = np.repeat(rc[active, ::-1][None], len(video), axis=0)
        xy[0] = seeds
        visible = np.ones(xy.shape[:2], bool)
        visible[-1, 0] = False
        return xy, visible
    reports = update_tracks(primitives, [frame(11), frame(12)], tracker=tracker)
    assert reports[0]['geometry']['status'] == 'ok'
    assert reports[0]['native_steps'] == [10,11,12]
    assert reports[0]['reference_step'] == 10
    np.testing.assert_array_equal(reports[0]['reference_pixels_rc'],
        obj['tracked_anchors']['cam_head']['reference_pixels_rc'])
    reading = primitives.instance_geometry.latest('selected', 'visible:tracked', 12)
    assert reading['method'] == 'cotracker3_anchor_pnp'
    assert reading['observed_step'] == 12 and not reading['usable_for_success']
    keep = reports[0]['geometry']['inlier_indices']
    np.testing.assert_allclose(reading['points_xyz_m'], expected[np.array(indices)[keep]], atol=1e-4)
    assert obj['tracked_anchors']['cam_head']['ids'] == identities
    assert not obj['tracked_anchors']['cam_head']['visible'][0]
    # A one-step action is accumulated with the next one, not declared a new
    # measurement or stitched across a missing interval.
    assert update_tracks(primitives, [frame(13)], tracker=tracker)[0]['reason'] == 'awaiting_short_clip'
    assert len(calls) == 1
    update_tracks(primitives, [frame(14)], tracker=tracker)
    assert len(calls) == 2
    assert len(calls[1][1]) == len(identities)-1  # occluded predictions not reused as observed queries


def test_missing_frame_cannot_be_silently_stitched(monkeypatch):
    primitives, frame, _, _ = setup(monkeypatch)
    def tracker(*args, **kwargs):
        pytest.fail('A discontinuous clip must be reacquired')
    result = update_tracks(primitives, [frame(12), frame(13)], tracker=tracker)
    assert result[0]['reason'] == 'noncontiguous_or_short_clip'
    assert primitives.instance_geometry.latest('selected', 'visible:tracked', 13) is None


def test_unbound_observation_attempt_has_an_explicit_failure_reason():
    primitive=NS(instance_geometry=ObjectState())
    result=update_tracks(primitive,[dict(native_step=12)])
    assert result[0]['reason']=='no_instance_anchors'
    assert result[0]['instance_id'] is None
    assert update_tracks(primitive,[])[0]['reason']=='no_continuous_frames'


def test_small_actions_accumulate_parallax_from_original_keyframe(monkeypatch):
    from pyrualean.continuous_observation import tools
    from pyrualean.hosts.robodojo_sight import View
    poses = [np.eye(4) for _ in range(3)]
    for pose, x in zip(poses, [0,.03,.06]):
        pose[:3,3] = [x,0,1.2]
    views = [View([[400,0,320],[0,400,240],[0,0,1]],p,(480,640)) for p in poses]
    rgb = np.zeros((480,640,3),np.uint8)
    mask = np.zeros((480,640),bool); mask[230:250,310:330] = True
    memory = ObjectState()
    memory.retain_anchors('selected',{}, {'cam_head':dict(rgb=rgb,mask=mask,view=views[0])},10,'start')
    anchors = memory.records['selected']['tracked_anchors']['cam_head']
    rays = views[0].rays(*anchors['pixels_rc'].T)
    points = views[0].pos+rays*((.82-views[0].pos[2])/rays[:,2])[:,None]
    primitive = NS(instance_geometry=memory,active_instance_id='selected')
    for end, view in zip([12,14],views[1:]):
        r,c,_ = view.project(points)
        def tracker(video,seeds,**kwargs):
            xy = np.repeat(np.c_[c,r][None],len(video),axis=0); xy[0]=seeds
            return xy,np.ones(xy.shape[:2],bool)
        monkeypatch.setattr(tools,'_view',lambda camera,state:view)
        frames = [dict(native_step=s,image_state={},vision={'cam_head':{'color':rgb}}) for s in (end-1,end)]
        result=update_tracks(primitive,frames,open_hand=True,tracker=tracker)
        assert result[0]['triangulated_points'] == (0 if end==12 else len(points))
    np.testing.assert_allclose(anchors['xyz_reference_m'],points,atol=1e-6)


def test_roma_runtime_does_not_load_the_legacy_encoder(monkeypatch):
    from pyrualean import part_grounding, phase_tools
    monkeypatch.setattr(phase_tools, 'supported', lambda robo: True)
    def forbidden(*args, **kwargs):
        pytest.fail('RoMa has its own DINOv2 backbone; do not instantiate another encoder')
    monkeypatch.setattr(part_grounding, 'Dinov2Features', forbidden)
    primitives = NS()
    kit = NS(robo=NS(_backend=NS(toolkit=NS(_primitives=primitives))), _globals={})
    harness = NS(provenance={}, prompt=lambda: 'unchanged planner')
    part_grounding.install(kit, harness, dinov2_assets='/unused-legacy-assets',
        dinov2_device='cuda', generic_perception=True, correspondence_backend='roma')
    assert primitives.visible_matcher.model is None
    assert primitives.visible_matcher.cropped is None
    assert primitives.visible_matcher.align_roll
    assert harness.prompt() == 'unchanged planner'


@pytest.mark.parametrize('open_hand', [True, False])
def test_2d_tracks_bootstrap_depth_only_during_open_hand_camera_motion(monkeypatch, open_hand):
    from pyrualean.continuous_observation import tools
    from pyrualean.hosts.robodojo_sight import View
    first_pose, second_pose = np.eye(4), np.eye(4)
    first_pose[:3,3] = [0,0,1.2]
    second_pose[:3,3] = [.08,0,1.2]
    k = [[400,0,320],[0,400,240],[0,0,1]]
    first, second = [View(k,p,(480,640)) for p in (first_pose,second_pose)]
    rgb = np.zeros((480,640,3),np.uint8)
    mask = np.zeros((480,640),bool); mask[190:290,260:380] = True
    memory = ObjectState()
    memory.retain_anchors('selected', {'constraints':[]},
        {'cam_left_wrist':dict(rgb=rgb,mask=mask,view=first)},10,'new-selection')
    anchors = memory.records['selected']['tracked_anchors']['cam_left_wrist']
    assert not np.isfinite(anchors['xyz_reference_m']).any()
    rays = first.rays(*anchors['pixels_rc'].T)
    expected = first.pos+rays*((.82-first.pos[2])/rays[:,2])[:,None]
    r,c,_ = second.project(expected)
    def tracker(video,seeds,**kw):
        xy = np.repeat(np.c_[c,r][None],len(video),axis=0); xy[0]=seeds
        return xy,np.ones(xy.shape[:2],bool)
    monkeypatch.setattr(tools,'_view',lambda camera,state:second)
    frames = [dict(native_step=step,image_state={},vision={'cam_left_wrist':{'color':rgb}}) for step in (11,12)]
    result = update_tracks(NS(instance_geometry=memory,active_instance_id='selected'),frames,
        open_hand=open_hand,tracker=tracker)
    if open_hand:
        assert result[0]['triangulated_points'] == len(expected)
        np.testing.assert_allclose(anchors['xyz_reference_m'],expected,atol=1e-6)
        assert memory.latest('selected','visible:tracked',12)['usable_for_view']
    else:
        assert result[0]['triangulated_points'] == 0
        assert not np.isfinite(anchors['xyz_reference_m']).any()
        assert memory.latest('selected','visible:tracked',12) is None
