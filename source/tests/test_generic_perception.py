from copy import deepcopy
from types import SimpleNamespace as NS
import numpy as np
import pytest

from pyrualean.active_perception import ActivePerception
from pyrualean.object_state import ObjectState, object_id, feature_id, measurement_record
from pyrualean.interaction_state import InteractionState
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.visible_correspondence import VisibleMatcher, measure_visible_feature


def view(x):
    pose = np.eye(4)
    pose[:3, 3] = [x, 0, 1.2]
    return calibrated_view(dict(shape=[224, 224], intrinsic_matrix=[[400, 0, 112], [0, 400, 112], [0, 0, 1]],
                                extrinsic_matrix=pose.tolist()))


class TokenFixture:
    """Known descriptors test geometry/filter contracts, not pretrained quality."""
    def __init__(self, images):
        self.images = images

    def frame_features(self, image):
        offset = 0 if image is self.images[0] else 6
        rr, cc = np.mgrid[7:224:14, 7:224:14]
        rc = np.c_[rr.ravel(), cc.ravel()]
        features = np.zeros((len(rc), 16*22))
        for i, (r, c) in enumerate(rc):
            features[i, int(r//14)*22+int(c//14)+offset] = 1
        return rc, features


def pair(shape):
    rgb = np.random.default_rng(31).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    other = np.zeros_like(rgb)
    other[:, :-84] = rgb[:, 84:]
    mask = np.zeros((224, 224), bool)
    if shape == 'broad':
        mask[60:175, 125:210] = True
    elif shape == 'elongated':
        mask[40:195, 150:174] = True
    else:
        r, c = np.mgrid[:224, :224]
        mask = ((r-112)**2+(c-164)**2 < 43**2) & ((r-112)**2+(c-164)**2 > 20**2)
    second = np.zeros_like(mask)
    second[:, :-84] = mask[:, 84:]
    return [view(0), view(.042)], [rgb, other], [mask, second]


@pytest.mark.parametrize('shape,seed', [('broad',[105,161]), ('elongated',[105,161]), ('boundary',[77,161])])
def test_one_matcher_handles_different_shapes_without_category_parameters(shape, seed):
    views, images, masks = pair(shape)
    fit = VisibleMatcher(TokenFixture(images)).match(views, images, masks, seed)
    assert fit['status'] == 'ok', fit
    assert fit['xyz_m'][2] == pytest.approx(1., abs=.001)
    assert fit['roundtrip_px'] == 0
    assert fit['geometry_kind'] == 'point' and fit['actionable']


def test_untextured_or_unseen_surface_never_becomes_a_precise_point():
    views, images, masks = pair('broad')
    images = [np.full_like(im, 127) for im in images]
    matcher = VisibleMatcher(TokenFixture(images))
    assert matcher.match(views, images, masks, [105,161])['reason'] == 'untextured_source_patch'
    masks[1][:] = False
    assert matcher.match(views, images, masks, [105,161])['status'] == 'unknown'


@pytest.mark.parametrize('delayed_image', [False, True])
def test_held_prediction_and_camera_use_the_same_observation(monkeypatch, delayed_image):
    from pyrualean import interaction_observation as module
    from pyrualean.hosts import robodojo_kinematics as kin
    from pyrualean.robodojo import _arm_state

    initial = dict(left_ee_pose=[0, 0, 1, 1, 0, 0, 0])
    pictured = dict(left_ee_pose=[.2, -.1, 1.2, *kin.quat_wxyz(kin.orientation(45, 30, 20))])
    current = dict(left_ee_pose=[-.3, .4, .7, 1, 0, 0, 0])
    original_view = module.tools._view('cam_left_wrist', initial)
    center = original_view.pos + original_view.rays(200., 300.) * .2
    surface = np.array([center, center + [.01, 0, 0], center + [0, .01, 0]])
    target = NS(center=center, surface=surface, query='selected object')
    # A recorded tool state can differ from the image both now and at binding.
    start = NS(hand=_arm_state(current, 'left'), target=target,
               before=dict(state=current, image_state=initial))
    obs = dict(state=current if delayed_image else pictured,
               image_state=pictured if delayed_image else None,
               vision={'cam_left_wrist': {'color': np.zeros((480, 640, 3), np.uint8)}})
    primitives = NS(env=NS(get_status=lambda: {'step': 9}))
    def stale_state():
        pytest.fail('Image geometry must not read a separately recorded robot state')
    loop = NS(robo=NS(state=stale_state),
              recovery=NS(perception=NS(primitives=primitives, carried={'left': start})),
              ask=lambda *args: {'views': {}}, active_perception=None)
    observer = module.FeatureObserver(loop)
    monkeypatch.setattr(observer, 'snapshot', lambda: (9, obs, {
        'cam_left_wrist': obs['vision']['cam_left_wrist']['color']}))
    robot = np.zeros((480, 640), bool)
    camera = module.tools._view('cam_left_wrist', pictured)
    monkeypatch.setattr(module.sight, 'robot_pixels', lambda *args, **kw: robot)
    monkeypatch.setattr(module.sam3_grasp, 'observe', lambda *args: (camera, [], robot))
    projected = []
    def record_projection(view, points, robot):
        projected.append(np.array(view.project(points)[:2]).T)
        return None
    monkeypatch.setattr(module.sam3_grasp, 'expected_region', record_projection)
    packet = observer.measure(NS(description={}, target=target, reference_target=None, holder='left'))
    # A rigidly held object stays at the same wrist-camera pixels under arbitrary
    # world translation and rotation. This also exercises flange/TCP separation.
    np.testing.assert_allclose(projected[0], np.array(original_view.project(surface)[:2]).T, atol=1e-4)
    np.testing.assert_allclose(packet['association']['cam_left_wrist']['source']['predicted_center_rc'],
                               [200, 300], atol=1e-4)


def test_visible_anchors_do_not_manufacture_hidden_contact_face():
    views, images, masks = pair('broad')
    frames = {name: dict(view=v, rgb=im, mask=m) for name,v,im,m in zip(('a','b'),views,images,masks)}
    result = measure_visible_feature(VisibleMatcher(TokenFixture(images)),
        dict(kind='plane', description='hidden contact face', extent='lower'), [], frames)
    assert result['status'] == 'unknown' and not result['actionable']
    assert any(c['geometry_kind']=='point' for c in result['constraints'])
    assert all(c['observability']=='visible' for c in result['constraints'])


def state(identity='object-1', description=None):
    return InteractionState('phase-one','task', description or {'source_feature':{'kind':'plane','extent':'upper'}},
        {'binding_id':'selection'}, NS(instance_id=identity, center=[0,0,1], query='thing', top_z=1))


def packet(z=1, step=1, evidence='frame-one'):
    return dict(status='observed',step=step,evidence_id=evidence,
                source=dict(status='ok',xyz_m=[0,0,z],sigma_m=.004,kind='plane'))


def test_identity_survives_phase_change_and_surface_measurements_stay_separate():
    loop,s=ActivePerception({}),state()
    loop.update(s,packet(),1)
    upper=feature_id(s.description['source_feature'])
    s.reference='phase-two'; s.description['relation']='lift'
    s.description['source_feature']['extent']='lower'
    lower=feature_id(s.description['source_feature'])
    loop.update(s,packet(.95,2,'frame-two'),2)
    assert loop.objects.latest('object-1',upper,2)['xyz_m'][2] == 1.
    assert loop.objects.latest('object-1',lower,2)['xyz_m'][2] == .95
    loop.after_action(s,None,3)
    assert loop.objects.latest('object-1',upper,3) is None
    assert loop.receipt(s,3)['objects'][0]['instance_id']=='object-1'


def test_execution_roles_share_one_physical_object_record():
    loop,s=ActivePerception({}),state()
    loop.update(s,packet(),1)
    second=state('object-2');second.reference_target=s.target
    second.use_objects(loop.objects)
    s.identity='confirmed';s.holder='right'
    same=state('object-1');same.use_objects(loop.objects)
    assert same.identity=='confirmed' and same.holder=='right'
    assert second.identity=='selected'
    assert same.object_record() is s.object_record() is loop.objects.records['object-1']


def test_native_adapter_preserves_geometry_type_and_observation_time():
    objects=ObjectState()
    for step in (1,10):
        objects.ingest(measurement_record(dict(status='ok',geometry_kind='plane_offset',surface_z_m=1.),
            instance='object-1',feature_key='native:surface',step=step,evidence='same-frame',method='rgb_patch'))
    f=objects.receipt(['object-1'],10)[0]['features'][0]
    assert f['observed_step']==1 and f['temporal_status']=='historical'
    assert f['geometry_kind']=='plane_offset' and not f['usable_for_success']


def test_repointing_replaces_the_position_without_fusing_different_points():
    loop,s=ActivePerception({}),state()
    for z,step in ((1.,1),(1.1,2)):
        reading=packet(z,step,str(step));reading['source']['semantic_status']='proposal'
        loop.update(s,reading,step)
    latest=loop.objects.latest('object-1',feature_id(s.description['source_feature']),2)
    assert latest['xyz_m'][2]==1.1


def test_reused_rgb_cannot_count_as_observation_gain():
    memory,s=ActivePerception({}),state()
    before=dict(status='observed',step=1,evidence_id='cached',source=dict(status='unknown'))
    after=packet(step=2,evidence='cached')
    v=view(0)
    result=memory.note_view(s,v,before,after,memory.question(s,before),[(np.array([0,0,1.]),np.eye(3))],s.identity)
    assert not result['useful'] and result['observed_gain']==0


def test_flat_colour_is_not_texture():
    views, images, masks = pair('broad')
    images = [np.full_like(im, [230,20,30]) for im in images]
    result = VisibleMatcher(TokenFixture(images)).match(views, images, masks, [105,161])
    assert result['reason']=='untextured_source_patch'


def test_geometry_gain_is_separate_from_complete_functional_parts():
    from pyrualean.perception_quality import quality, observation_gain
    before=dict(status='observed',step=1,evidence_id='one',source=dict(status='unknown'))
    after=dict(status='observed',step=2,evidence_id='two',source=dict(status='unknown',constraints=[
        dict(status='ok',geometry_kind='point',xyz_m=[0,0,1.],sigma_m=.004)]))
    q=quality(after)
    assert q['visible_points']==1 and q['functional_parts']==0
    assert q['metric_accuracy_m'] is None
    assert observation_gain(before,after)['observed_gain']>0


def test_visible_surface_is_saved_and_used_without_claiming_hidden_contact():
    memory, s = ActivePerception({}), state()
    reading = dict(status='observed', step=4, evidence_id='surface-frame', source=dict(status='unknown',
        visible_surface=dict(status='ok', xyz_m=[.12, .04, .98], geometry_kind='visible_surface',
            sigma_m=.006, actionable=False, usable_for_view=True, usable_for_contact=False)))
    memory.update(s, reading, 4)
    stored = memory.objects.latest('object-1', 'visible:surface', 4)
    assert stored['xyz_m'] == [.12, .04, .98]
    assert not stored['usable_for_contact']
    np.testing.assert_allclose(memory.planning_points(s, reading, 4), [[.12, .04, .98]])
    # Another task phase can aim at the latest observed patch, without turning
    # it into a measurement of that phase's invisible feature.
    s.description['source_feature']['description'] = 'unseen contact'
    np.testing.assert_allclose(memory.planning_points(s, {'source': {'status': 'unknown'}}, 5), [[.12, .04, .98]])


def test_one_reference_view_is_invalidated_by_motion_and_holding():
    objects = ObjectState()
    frame = dict(view=view(0), rgb=np.zeros((224,224,3), np.uint8), mask=np.ones((224,224), bool))
    objects.retain_view('one', 2, 'wrist', frame, 'rgb2')
    assert objects.reference_view('one', 2) is None
    assert objects.reference_view('one', 3)['evidence_id'] == 'rgb2'
    # A camera-only observation does not invalidate stationary-instance state.
    objects.retain_view('one', 4, 'wrist', frame, 'rgb4')
    assert objects.reference_view('one', 5)['step'] == 4
    objects.retain_view('one', 5, 'head', frame, 'rgb5')
    assert objects.reference_view('one', 6, 'wrist')['step'] == 4
    assert objects.reference_view('one', 6, 'head')['step'] == 5
    objects.invalidate_motion('one', 5)
    assert objects.reference_view('one', 6) is None
    objects.retain_view('one', 6, 'wrist', frame, 'rgb6')
    objects.records['one']['holder'] = 'left'
    assert objects.reference_view('one', 7) is None


def test_reference_history_is_bounded_causal_and_motion_scoped():
    objects=ObjectState()
    frame=dict(view=view(0),rgb=np.zeros((224,224,3),np.uint8),mask=np.ones((224,224),bool))
    for step in (1,2,3,4,4):
        objects.retain_view('one',step,'wrist',frame,f'rgb{step}')
    assert [r['step'] for r in objects.reference_candidates('one',5,'wrist')]==[4,3,2]
    assert [r['step'] for r in objects.reference_candidates('one',4,'wrist')]==[3,2]
    assert objects.reference_candidates('one',70,'wrist')==[]
    objects.invalidate_motion('one',5)
    assert objects.reference_candidates('one',6,'wrist')==[]
    objects.retain_view('one',6,'wrist',frame,'fresh')
    assert [r['step'] for r in objects.reference_candidates('one',7,'wrist')]==[6]
    objects.records['one']['holder']='left'
    assert objects.reference_candidates('one',7,'wrist')==[]


def test_approach_refresh_can_pair_with_previous_wrist_but_closure_invalidates_it():
    from pyrualean.interaction_loop import InteractionLoop
    memory, selected = ActivePerception({}), state()
    selected.target = NS(instance_id='selected')
    selected.use_objects(memory.objects)
    frame = dict(view=view(0), rgb=np.zeros((224, 224, 3), np.uint8), mask=np.ones((224, 224), bool))
    memory.objects.retain_view('selected', 2, 'wrist', frame, 'rgb2')
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy, loop.new_close_arm, loop.current = False, None, selected
    loop.active_perception = memory
    loop.observer = NS(primitives=NS(env=NS(get_status=lambda: {'step': 5})))
    loop.robo = NS(OPEN=-1, CLOSE=1)
    loop.publish = lambda *args, **kwargs: None
    references = []
    def refresh(*, semantic):
        assert semantic is False
        references.append(memory.objects.reference_view('selected', 5, 'wrist'))
    loop.refresh = refresh
    loop.after('move_to', dict(arm='left', gripper=-1), NS(steps_used=3), None)
    assert references[0]['evidence_id'] == 'rgb2'
    loop.after('set_gripper', dict(arm='left', gripper=1), NS(steps_used=1), None)
    assert memory.objects.reference_view('selected', 6, 'wrist') is None


def test_view_request_can_focus_one_missing_part_and_switch_after_failure():
    memory,s=ActivePerception({}),state()
    s.reference_target=NS(instance_id='support',center=[.2,0,1],query='reference',top_z=1)
    packet=dict(status='observed',step=1,evidence_id='rgb',source=dict(status='unknown'),destination=dict(status='unknown'))
    features=memory.planning_points(s,packet,1)
    assert len(features)==1 and memory.request(s,packet)['roles']==['source']
    memory.note_view(s,view(0),packet,packet,memory.question(s,packet),features,s.identity)
    assert memory.request(s,packet)['roles']==['destination']


def test_unknown_relation_cannot_inherit_a_previous_success_certificate():
    memory,s=ActivePerception({}),state()
    memory.objects.relation('object-1','support','support','relation_confirmed',10,'rgb10')
    memory.objects.relation('object-1','support','support','unknown',12,'rgb12')
    relations=memory.receipt(s,12)['objects'][0]['verification']
    assert len(relations)==1 and relations[0]['status']=='unknown' and relations[0]['observed_step']==12


def test_native_motion_prediction_keeps_original_visual_time():
    memory,s=ActivePerception({}),state()
    memory.objects.ensure('object-1')['prediction']=dict(center_xyz=np.array([.1,0,1.]),
        source_frame=(1,'rgb'),kind='held_prediction',step=5)
    p=memory.receipt(s,5)['objects'][0]['prediction']
    assert p['status']=='predicted' and p['observed_step']==1 and p['prediction_step']==5
    assert not p['usable_for_contact'] and not p['usable_for_success']


def test_generic_intent_does_not_turn_curved_contact_into_flat_faces():
    from pyrualean.interaction_observation import describe
    reply=dict(target='selected object',reference='selected support',relation='place_on',
        source_feature=dict(kind='point',description='curved contact region'),
        destination_feature=dict(kind='plane',description='support patch'))
    result=describe({},'rest the selected object on the support',lambda *args: deepcopy(reply),generic=True)
    assert result['source_feature']['kind']=='point'
    assert result['source_feature']['extent'] is None


def test_partial_geometry_cannot_pass_the_action_gate():
    from pyrualean.interaction_loop import actionable
    assert not actionable(dict(status='ok',geometry_kind='point',kind='plane',actionable=False))
    assert actionable(dict(status='ok',geometry_kind='opening',actionable=True))


@pytest.mark.parametrize('radius',[.018,.060])
def test_boundary_geometry_recovers_openings_without_category_size_rules(radius):
    from pyrualean.hosts.robodojo_sight import View
    center=np.array([.10,-.03,.94])
    normal=np.array([.36,0.,np.sqrt(1-.36**2)])
    tangent=np.array([0.,1.,0.])
    angles=np.linspace(0,2*np.pi,64,endpoint=False)
    rim=center+radius*(np.cos(angles)[:,None]*tangent+np.sin(angles)[:,None]*np.cross(normal,tangent))
    proposals=[]
    for i,position in enumerate(([-.17,-.11,1.39],[.06,-.25,1.44],[.29,.17,1.43])):
        pose=np.eye(4);pose[:3,3]=position
        camera=View([[290.,0,320.],[0,290.,240.],[0,0,1]],pose,(480,640))
        r,c,_=camera.project(rim)
        proposals.append(dict(camera=str(i),view=camera,rim_rc=np.c_[r,c]))
    result=measure_visible_feature(None,dict(kind='opening'),proposals,{},center_prior=center+[.004,-.003,.006])
    assert result['status']=='ok' and result['actionable']
    np.testing.assert_allclose(result['xyz_m'],center,atol=.001)
    assert result['radius_m']==pytest.approx(radius,abs=.001)


def test_failed_triangulation_preserves_the_actual_rejection():
    from pyrualean.interaction_observation import fit_feature
    result=fit_feature([dict(step=1,view=view(0),camera='a',center_rc=[105,161]),
                        dict(step=1,view=view(.042),camera='b',center_rc=[135,77])],'point')
    assert result['status']=='unknown'
    assert result['reason']=='inconsistent_correspondence'
    assert result['rejected_pairs'][0]['diagnostics']['reprojection_error_px']


def test_native_geometry_and_contact_write_to_the_same_instance_store():
    from pyrualean.interaction_state import InstanceGeometry
    native=InstanceGeometry()
    identity=native.bind((4,'rgb'),'head',np.ones((8,8),bool))
    native.observe(identity,(4,'rgb'),dict(views=2,height_m=.04,kind='prism',match=.9),
        dict(center_xyz=[0,0,1],top_z=1.02,width_m=.03,length_m=.04))
    native.observe_contact(identity,dict(status='measured',step=4,xyz_m=[0,0,1.02],normal=None))
    obj=native.receipt([identity],4)[0]
    assert {f['geometry_kind'] for f in obj['features']}=={'point','envelope'}
    assert all(f['status']=='ok' and not f['usable_for_success'] for f in obj['features'])
    assert native.records[identity]['pose'] is native.records[identity]['features']['native:visible_extent']['last_reliable']


def test_old_relation_success_is_explicitly_historical_after_motion():
    memory,s=ActivePerception({}),state()
    memory.objects.relation('object-1','support','support','relation_confirmed',1,'rgb')
    memory.after_action(s,None,2)
    r=memory.receipt(s,2)['objects'][0]['verification'][0]
    assert r['temporal_status']=='historical' and not r['usable_for_success']


def test_old_native_observation_cannot_rewind_the_shared_prediction():
    objects=ObjectState()
    identity=objects.bind((4,'rgb'),'head',np.ones((4,4),bool))
    reading=dict(views=2,height_m=.04,kind='prism',match=.9)
    geometry=dict(center_xyz=[.1,0,1],top_z=1.02,width_m=.03,length_m=.04)
    objects.observe(identity,(4,'rgb'),reading,geometry)
    objects.observe(identity,(2,'older'),reading,{**geometry,'center_xyz':[0,0,.9]})
    assert objects.records[identity]['prediction']['step']==4
    np.testing.assert_allclose(objects.records[identity]['prediction']['center_xyz'],[.1,0,1])
