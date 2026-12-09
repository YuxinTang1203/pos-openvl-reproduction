"""Known 3D surfaces isolate matching geometry from pretrained feature quality."""
import cv2
import numpy as np
import pytest

from pyrualean.hosts.robodojo_sight import View
from pyrualean.visible_correspondence import VisibleMatcher, measure_visible_feature


def perspective_pair(scale=2.5, roll=35., outliers=False):
    first_pose = np.eye(4)
    first_pose[:3, 3] = [0, 0, 1.3]
    first = View([[400, 0, 112], [0, 400, 112], [0, 0, 1]], first_pose, (224, 224))
    second_pose = np.eye(4)
    second_pose[:3, 3] = [.09, -.02, 1.3]
    z = second_pose[:3, 3]-[0, 0, 1.]
    z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    angle = np.deg2rad(roll)
    rotate = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    second_pose[:3, :3] = np.column_stack((x, y, z)) @ rotate
    focal = 400/scale
    second = View([[focal, 0, 112], [0, focal, 112], [0, 0, 1]], second_pose, (224, 224))

    def physical(rc):
        ray = first.rays(rc[:, 0], rc[:, 1])
        return first.pos+ray*((1.-first.pos[2])/ray[:, 2])[:, None]

    def project(points):
        r, c, _ = second.project(points)
        return np.c_[r, c]

    corners = np.array([[40, 40], [40, 184], [184, 184], [184, 40]], np.float32)
    homography = cv2.getPerspectiveTransform(corners[:, ::-1].copy(), project(physical(corners))[:, ::-1].astype(np.float32))
    rng = np.random.default_rng(46)
    image = cv2.resize(rng.integers(0, 256, (56, 56, 3), np.uint8), (224, 224), interpolation=cv2.INTER_CUBIC)
    mask = np.zeros((224, 224), np.uint8)
    mask[40:184, 40:184] = 1
    other = cv2.warpPerspective(cv2.GaussianBlur(image, (0, 0), max(.1, scale/2)), homography, (224, 224))
    other_mask = cv2.warpPerspective(mask, homography, (224, 224), flags=cv2.INTER_NEAREST).astype(bool)
    rr, cc = np.mgrid[49:183:14, 49:183:14]
    a = np.c_[rr.ravel(), cc.ravel()]
    b = project(physical(a))
    if outliers:
        b[::5] += [20, -15]
    features = np.eye(len(a), dtype=np.float32)

    class KnownFeatures:
        calls = 0
        def region_features(self, rgb, selected):
            self.calls += 1
            return (a if np.array_equal(rgb, image) else b), features

    seed = np.array([105., 133.])
    return [first, second], [image, other], [mask.astype(bool), other_mask], KnownFeatures(), seed, physical(seed[None])[0]


@pytest.mark.parametrize('scale,roll', [(1., 35.), (2.5, 0.), (2.5, 35.), (3.5, -40.)])
def test_scaled_and_rotated_views_recover_the_same_world_point(scale, roll):
    views, images, masks, features, seed, expected = perspective_pair(scale, roll)
    result = VisibleMatcher(features).match(views, images, masks, seed)
    assert result['status'] == 'ok', result
    assert result['group_support'] >= 4
    assert np.linalg.norm(np.subtract(result['xyz_m'], expected)) < .004


def test_group_rejects_coarse_outliers_and_is_reused_for_more_points():
    views, images, masks, features, seed, expected = perspective_pair(outliers=True)
    matcher = VisibleMatcher(features)
    result = matcher.match(views, images, masks, seed)
    assert result['status'] == 'ok', result
    assert np.linalg.norm(np.subtract(result['xyz_m'], expected)) < .004
    matcher.match(views, images, masks, seed+[7, 0])
    assert features.calls == 2


def test_a_hidden_requested_part_does_not_discard_visible_surface_geometry():
    views, images, masks, features, seed, expected = perspective_pair()
    frames = {str(i): dict(view=v, rgb=im, mask=m) for i, (v, im, m) in enumerate(zip(views, images, masks))}
    result = measure_visible_feature(VisibleMatcher(features),
        {'kind': 'plane', 'description': 'hidden contact region'}, [], frames)
    assert result['status'] == 'unknown'
    assert result['visible_surface']['status'] == 'ok'
    assert result['visible_surface']['usable_for_view']
    assert not result['visible_surface']['usable_for_contact']
    assert max(abs(p[2]-1.) for p in result['visible_surface']['points_xyz_m']) < .008


@pytest.mark.parametrize('lost_projection', [False, True])
@pytest.mark.parametrize('semantic_mode', ['available', 'unavailable', 'not_requested'])
def test_observer_reuses_a_stationary_instance_view_for_actual_measurement(monkeypatch, lost_projection, semantic_mode):
    from types import SimpleNamespace as NS
    from pyrualean import interaction_observation as module
    from pyrualean.object_state import ObjectState
    from pyrualean.interaction_state import InteractionState
    views, images, masks, features, seed, expected = perspective_pair()
    index = [0]
    frame_index = lambda: int(index[0] == 2)
    camera_name = lambda: 'cam_head' if index[0] == 1 else 'cam_left_wrist'
    memory = ObjectState()
    primitives = NS(instance_geometry=memory, visible_matcher=VisibleMatcher(features),
        env=NS(get_status=lambda: {'step': index[0]+1}))
    requests = []
    def ask(*args):
        requests.append(1)
        if semantic_mode == 'unavailable':
            raise RuntimeError('semantic model budget exhausted')
        if semantic_mode == 'not_requested':
            pytest.fail('Geometry-only observation must not call the semantic API')
        return {'views': {camera_name(): None}}
    loop = NS(recovery=NS(perception=NS(primitives=primitives)), active_perception=NS(), ask=ask)
    observer = module.FeatureObserver(loop)
    monkeypatch.setattr(observer, 'snapshot', lambda: (index[0]+1,
        {'state': {'index': frame_index()}}, {camera_name(): images[frame_index()]}))
    monkeypatch.setattr(module.tools, '_view', lambda c, state: views[state['index']])
    robot = np.zeros(masks[0].shape, bool)
    monkeypatch.setattr(module.sight, 'robot_pixels', lambda *args, **kw: robot)
    monkeypatch.setattr(module.sam3_grasp, 'observe', lambda *args:
        (views[frame_index()], [masks[frame_index()]], robot))
    monkeypatch.setattr(module.sam3_grasp, 'expected_region', lambda *args:
        robot if lost_projection and index[0] == 2 else masks[frame_index()])
    target = NS(instance_id='selected', query='selected item', center=expected,
                surface=np.array([expected]))
    state = InteractionState('one', 'inspect visible material',
        {'source_feature': {'kind':'plane', 'description':'unseen contact'}}, {}, target)
    first = observer.measure(state, semantic=semantic_mode != 'not_requested')
    assert not first['source']['constraints']
    index[0] = 1
    observer.measure(state, semantic=semantic_mode != 'not_requested')  # Keep the wrist reference.
    index[0] = 2
    second = observer.measure(state, semantic=semantic_mode != 'not_requested')
    assert second['temporal_references']['source'][0]['step'] == 1
    assert second['source']['visible_surface']['status'] == 'ok'
    assert second['source']['status'] == 'unknown'  # no invented hidden face
    assert len(requests) == (0 if semantic_mode == 'not_requested' else 3)
    assert second['semantic_proposals']['status'] == (
        'observed' if semantic_mode == 'available' else semantic_mode)
    if lost_projection:
        assert second['association']['cam_left_wrist']['source']['method'] == 'static_reference_correspondence'


def test_reference_association_does_not_choose_between_distinct_supported_masks():
    views, images, masks, features, _, _ = perspective_pair()
    rows, cols = np.nonzero(masks[1])
    left, right = masks[1].copy(), masks[1].copy()
    left[:, int(np.median(cols)):] = False
    right[:, :int(np.median(cols))] = False
    reference = dict(view=views[0], rgb=images[0], mask=masks[0])
    selected, diagnostics = VisibleMatcher(features).associate_reference(reference, views[1], images[1], [left, right])
    assert all(d['accepted'] for d in diagnostics), diagnostics
    assert selected is None
def test_older_keyframe_is_used_only_when_current_and_latest_geometry_fail():
    from types import SimpleNamespace
    from pyrualean.visible_correspondence import measure_visible_feature
    calls=[]
    class Matcher:
        def match(self,views,images,masks,seed):
            marker=int(images[1][0,0,0]);calls.append(marker)
            if marker==1:
                return dict(status='unknown',reason='weak_match')
            return dict(status='ok',xyz_m=[.1,.2,.8],sigma_m=.001,method='test',
                covariance_m2=np.eye(3).tolist(),geometry_kind='point')
    def frame(value,**extra):
        return dict(view=SimpleNamespace(shape=(32,32)),rgb=np.full((32,32,3),value,np.uint8),
                    mask=np.ones((32,32),bool),**extra)
    frames={'wrist':frame(0),'previous:wrist':frame(1,reference_camera='wrist',reference_rank=0),
        'previous:wrist:2':frame(2,reference_camera='wrist',reference_rank=1),
        'previous:wrist:1':frame(3,reference_camera='wrist',reference_rank=2)}
    result=measure_visible_feature(Matcher(),{},[],frames)
    assert result['visible_surface']['status']=='ok'
    assert 1 in calls and 2 in calls and 3 not in calls
    assert all(p['cameras']==['wrist','previous:wrist:2'] for p in result['constraints'])
    calls.clear();frames['previous:wrist']=frame(2,reference_camera='wrist',reference_rank=0)
    result=measure_visible_feature(Matcher(),{},[],frames)
    assert result['visible_surface']['status']=='ok' and set(calls)=={2}
