from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean.interaction_state import InteractionState, contact_margin, select_mask
from pyrualean.interaction_loop import InteractionLoop, InteractionPending, grasp_options
from pyrualean.interaction_observation import fit_feature, pixel
from pyrualean.precision_execution import PrecisionExecution
from pyrualean.ablation_v17 import validate_options


def test_held_relation_view_is_not_vetoed_by_coarse_robot_silhouette():
    import json
    from pathlib import Path
    from pyrualean.interaction_loop import candidate_view_score
    from pyrualean.precision_execution import select_wrist_pose
    from pyrualean.active_perception import view_score
    from pyrualean.hosts import robodojo_sight as sight
    data=json.loads((Path(__file__).parent/'fixtures/held_observation_state.json').read_text())
    robot=data['public_state'];points=np.asarray(data['points']);fixed={}
    for arm in ('left','right'):
        s=robot[arm]
        fixed[arm+'_arm_joint_state']=s['joints']
        fixed[arm+'_ee_pose']=s['eef_pos']+s['eef_quat']
        fixed[arm+'_ee_joint_state']=s['gripper']
    initial=SimpleNamespace(**robot['right']);holder=SimpleNamespace(**robot['left'])
    initial_view=sight.wrist_view(initial.eef_pos+initial.eef_quat)
    def plan(approximate):
        return select_wrist_pose('right',initial,'left',holder,points.mean(axis=0),
            score_view=lambda view:candidate_view_score(view,points,fixed,'right',
                lambda v:view_score(v,list(points),initial_view.pos),approximate_occlusion=approximate),
            step_budget=200,near_views=True)
    assert plan(False) is None
    result=plan(True)
    assert result is not None
    assert np.linalg.norm(np.subtract(result[0],initial.tcp_pos))>.02


@pytest.mark.parametrize('missing', [None, {}, {'kind': None}])
def test_lift_intent_does_not_require_destination_contact_features(missing):
    from pyrualean.interaction_observation import contact_intent, describe
    raw = dict(relation='lift', source_feature=missing, destination_feature=missing,
               object_query='selected visible object')
    intent = contact_intent('Pick up the selected object', lambda *args: raw)
    assert intent['destination_feature'] == {'kind':'point', 'description':'none'}
    description = describe({}, 'Pick up the selected object', lambda *args:
        {'target':'selected visible object', 'relation':'lift', 'reference':None}, intent=intent, generic=True)
    assert description['source_feature']['kind'] == 'point'
    assert description['reference'] is None


def test_contact_intent_keeps_missing_destination_unknown_when_contact_is_requested():
    from pyrualean.interaction_observation import contact_intent
    with pytest.raises(ValueError, match='Unresolved instructed contact feature'):
        contact_intent('Insert it into the opening', lambda *args:
            dict(relation='pass_through', source_feature={'kind':'axis'}, destination_feature=None))


def test_instance_geometry_does_not_share_height_between_masks_or_after_motion():
    from pyrualean.interaction_state import InstanceGeometry
    memory=InstanceGeometry()
    a=np.zeros((20,20),bool);a[1:6,1:6]=True
    b=np.zeros_like(a);b[10:16,10:16]=True
    first=memory.bind((0,'frame'), 'cam_head', a)
    measurement=dict(views=2,height_m=.06,kind='prism',match=.9)
    geo=dict(center_xyz=[.1,.2,.8],top_z=.825,width_m=.03,length_m=.04)
    memory.observe(first,(0,'frame'),measurement,geo)
    second=memory.bind((0,'frame'),'cam_head',b)
    assert first != second
    assert memory.prior(second,(0,'frame')) is None
    assert memory.prior(first,(0,'frame')) == (.06,'prism',.9)
    shape=memory.records[first]['shape'].copy()
    memory.selected=first
    assert memory.bind((7,'moved'),'cam_left_wrist',b)==first
    assert memory.prior(first,(7,'moved')) is None
    memory.observe(first,(7,'moved'),{**measurement,'height_m':.09},
                   {**geo,'center_xyz':[.1,.2,.83],'top_z':.855})
    assert memory.records[first]['shape']==shape
    assert memory.records[first]['pose']['top_z']==.855
    memory.invalidate(first)
    assert memory.records[first]['pose'] is None
    assert memory.records[first]['shape']==shape


def test_instance_prediction_is_not_a_new_visual_measurement():
    from pyrualean.interaction_state import InstanceGeometry
    memory = InstanceGeometry()
    identity = memory.bind((0, 'frame'), 'head', np.ones((4, 4), bool))
    center = np.array([.1, .2, .8])
    surface = np.array([[.09, .19, .82], [.11, .19, .82], [.11, .21, .82], [.09, .21, .82]])
    memory.observe(identity, (0, 'frame'), dict(views=2, height_m=.06, kind='prism', match=.9),
                   dict(center_xyz=center, top_z=.82, width_m=.02, length_m=.02), surface=surface)
    a, b = np.eye(4), np.eye(4)
    b[2, 3] = .1
    memory.advance({'left': a}, {'left': b}, {})
    np.testing.assert_allclose(memory.records[identity]['prediction']['center_xyz'], center)
    memory.attach(identity, 'left', a, b, center=center, surface=surface)
    np.testing.assert_allclose(memory.records[identity]['prediction']['center_xyz'], center + [0, 0, .1])
    assert memory.records[identity]['pose']['native_source_frame'] == (0, 'frame')
    assert memory.prior(identity, (1, 'new')) is None
    memory.advance({'left': b}, {'left': a}, {'left': 1.})
    assert memory.records[identity]['holder'] is None
    np.testing.assert_allclose(memory.records[identity]['prediction']['center_xyz'], center)
    memory.advance({'left': a}, {'left': b}, {})
    np.testing.assert_allclose(memory.records[identity]['prediction']['center_xyz'], center)


def state():
    return InteractionState('one', 'move selected object', {}, {}, None)


def test_prepared_candidate_delivery_reuses_current_binding_only():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = state()
    loop.prepared_candidate_handoff = True
    binding = {'binding_id': 'selected', 'candidate_number': 2, 'camera': 'cam_head', 'source_step': 7}
    loop.current.binding = binding
    frame = {'current_camera_pixels': True}
    loop.kit = SimpleNamespace(evidence_adapter=SimpleNamespace(
        groundings={'selected': {'source_image_id': 'frame_0001'}},
        frame_context=lambda ref: frame,
    ))
    report = {'reason': 'prepared', 'binding': binding, 'target': {'query': 'block'}}
    loop.reports = [report]
    assert loop.take_reports()[0]['prepared_candidate'] == binding

    frame['current_camera_pixels'] = False
    loop.reports = [report]
    assert 'prepared_candidate' not in loop.take_reports()[0]

    frame['current_camera_pixels'] = True
    loop.current.binding = {**binding, 'candidate_number': 1}
    loop.reports = [report]
    assert 'prepared_candidate' not in loop.take_reports()[0]

    loop.current.binding = binding
    loop.prepared_candidate_handoff = False
    loop.reports = [report]
    assert 'prepared_candidate' not in loop.take_reports()[0]


def test_identity_survives_geometry_invalidation_and_budget_does_not_reset():
    s = state()
    s.identity = 'confirmed'
    s.measured_step = 7
    assert all(s.consume('view') for _ in range(3))
    s.invalidate('rotation')
    assert s.measured_step == -1 and s.identity == 'confirmed'
    assert not s.consume('view')
    assert s.consume('restage') and not s.consume('restage')


def test_two_nonimproving_corrections_trigger_recovery():
    s = state()
    assert s.observe_error(.015)
    assert s.observe_error(.0149)
    assert not s.observe_error(.0151)


def test_instance_point_rejects_two_distinct_overlapping_masks():
    a = np.zeros((20, 20), bool)
    b = a.copy()
    a[2:12, 2:12] = True
    b[8:18, 8:18] = True
    assert select_mask([a, b], [10, 10]) is None
    assert select_mask([a, b], [4, 4]) == 0
    assert select_mask([a, a.copy()], [4, 4]) == 0


def test_pixel_coordinates_preserve_named_image_geometry():
    assert pixel([1000, 1000], (480, 640, 3)) == [479., 639.]
    for value in (None, [float('nan'), 2], [-1, 3], [1, 2, 3]):
        assert pixel(value, (480, 640)) is None


def test_asynchronous_moving_object_never_triangulates():
    samples = [{'step': 1}, {'step': 2}]
    assert fit_feature(samples, 'point')['reason'] == 'asynchronous_object_observations'


def test_clearance_includes_material_radius_and_measurement_uncertainty():
    hole = dict(status='ok', kind='opening', radius_m=.020, sigma_m=.002)
    rod = dict(status='ok', kind='axis', radius_m=.007, sigma_m=.002)
    assert 0 < contact_margin(hole, rod) < .007
    assert contact_margin(hole, {**rod, 'radius_m': .019}) < 0
    assert contact_margin(hole, {**rod, 'radius_m': None}) is None


def test_candidate_budget_and_no_task_lookup():
    x, y = np.meshgrid(np.linspace(-.02, .02, 9), np.linspace(-.01, .01, 9))
    target = SimpleNamespace(surface=np.c_[x.ravel(), y.ravel(), np.full(x.size, .81)], center=[0., 0., .79])
    options = list(grasp_options(target, None))
    assert 0 < len(options) <= 12
    assert all(.008 <= width <= .095 for _, width in options)


def test_destination_authority_is_scoped_even_on_failure():
    precision = PrecisionExecution.__new__(PrecisionExecution)
    precision.destination_authorized = False
    with pytest.raises(RuntimeError):
        with precision.authorize_destination():
            assert precision.destination_authorized
            raise RuntimeError('motion failed')
    assert not precision.destination_authorized


def test_live_configuration_rejects_missing_precision_capability():
    config = dict(kind='v17_ablation', profile='fusion', openvl={'enabled': True, 'config': 'unused'},
                  outcome_verification=True, interaction_recovery=True, scene_adaptation=True,
                  precision_execution=True, precision_active_view=True, contact_execution=True,
                  interaction_loop=True)
    validate_options(config)
    with pytest.raises(ValueError, match='complete precision'):
        validate_options({**config, 'precision_execution': False})
    with pytest.raises(ValueError, match='sole action coordinator'):
        validate_options({**config, 'task_relations': True})
    validate_options({**config, 'grasp_approach_arms': ['left', 'right']})
    with pytest.raises(ValueError, match='distinct allowed arms'):
        validate_options({**config, 'grasp_approach_arms': ['right', 'right']})


def test_grasp_arm_preflight_respects_fresh_binding_and_allowed_open_arms():
    goal = [-.134, -.039, .885]
    step = 3
    hands = {arm: SimpleNamespace(joints=[0.] * 6, gripper=1.) for arm in ('left', 'right')}
    robot_state = SimpleNamespace(arm=hands.__getitem__, truncated=False)
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.robo = SimpleNamespace(state=lambda step=-1: robot_state)
    loop.observer = SimpleNamespace(primitives=SimpleNamespace(
        env=SimpleNamespace(get_status=lambda: {'step': step})))
    reports = []
    loop.recovery = SimpleNamespace(phases=SimpleNamespace(
        event=lambda name, **report: reports.append((name, report))))
    loop.current = state()
    loop.current.target = SimpleNamespace(center=[-.134, -.039, .780], top_z=.795)
    loop.current.binding['source_step'] = step
    loop.grasp_approach_arms = ('left', 'right')

    def preview(preferred='right'):
        return loop.select_grasp_arm(goal, preferred=preferred, pitch=90., yaw=0.)

    report = preview()
    assert report['arm'] == 'left' and report['candidates']['right']['status'] == 'unreachable'
    assert reports[-1][0] == 'grasp_arm_preflight' and reports[-1][1]['native_step'] == step
    assert preview('left')['arm'] == 'left'

    hands['left'].gripper = .2
    report = preview()
    assert report['arm'] is None and report['candidates']['left']['status'] == 'gripper_not_open'
    loop.grasp_approach_arms = ('right',)
    assert set(preview()['candidates']) == {'right'}

    loop.current.binding['source_step'] = step - 1
    assert preview()['status'] == 'stale_grasp_binding'
    loop.current.holder = 'right'
    assert preview()['status'] == 'no_bound_pregrasp'


def test_unknown_identity_does_not_authorize_release_after_unhelpful_view():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = state()
    loop.reobserve = lambda arm: False
    with pytest.raises(InteractionPending, match='instance_unconfirmed'):
        loop.align('right', release=True)


def test_internal_scope_does_not_reenter_coordinator():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    with loop.internal():
        assert loop.before('move_to', {}) is False
    assert not loop.busy


def test_precision_keeps_instance_motion_observer_when_collecting_contact_frames():
    precision = PrecisionExecution.__new__(PrecisionExecution)
    outer, inner = [], []
    observer = outer.append
    precision.primitives = SimpleNamespace(contact_frame=observer)
    precision.legacy_feedback = False
    def motion(xyz, **params):
        precision.primitives.contact_frame("actual RGB frame")
        return "native result"
    assert precision.motion_with_frames(motion, [0., 0., .8], {}, None, clip=inner) == "native result"
    assert outer == inner == ["actual RGB frame"]
    assert precision.primitives.contact_frame is observer


@pytest.mark.parametrize("name", ["move_to", "set_gripper"])
def test_inline_and_standalone_open_require_the_same_evidence(name):
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    loop.current.holder = 'left'
    loop.robo = SimpleNamespace(OPEN=-1, CLOSE=1, state=lambda: SimpleNamespace(arm=lambda _: object()))
    seen = []
    def deny(arm, release=False):
        seen.append((arm, release))
        raise InteractionPending('not aligned')
    loop.align = deny
    loop.robo.set_gripper = lambda arm, value: deny(arm, release=True)
    with pytest.raises(InteractionPending, match='not aligned'):
        loop.before(name, dict(arm='left', gripper=-1, xyz=[0., 0., .8]))
    assert seen == [('left', True)]


def test_unknown_axis_cannot_authorize_narrow_passage():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = state()
    loop.current.identity = 'confirmed'
    loop.current.description = {'relation': 'pass_through'}
    loop.refresh = lambda: {'source': dict(status='ok', xyz_m=[0., 0., .82], axis=None),
                            'destination': dict(status='ok', xyz_m=[0., 0., .8], axis=[0., 0., 1.])}
    with pytest.raises(InteractionPending, match='contact_axis_unresolved'):
        loop.align('left')


def test_bound_instance_wins_over_later_nearby_localization(monkeypatch):
    from pyrualean import interaction_loop as module
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    selected, distractor = object(), object()
    loop.current.target = selected
    loop.current.contact = {'xyz_m': [0., 0., .8]}
    hand = SimpleNamespace(tcp_pos=[0., 0., .8])
    loop.robo = SimpleNamespace(CLOSE=1, state=lambda: SimpleNamespace(arm=lambda _: hand))
    loop.recovery = SimpleNamespace(perception=SimpleNamespace(commands={}))
    loop.observer = SimpleNamespace(primitives=SimpleNamespace(env=SimpleNamespace(get_status=lambda: {'step': 83})))
    loop.bound_staging = 'selected RGB before approach'
    loop.ensure_identity_reference = lambda arm: None
    monkeypatch.setattr(module.tools, '_obs', lambda _: 'actual close RGB')
    context = loop.closing_context('set_gripper', 'left', 1, SimpleNamespace(target=distractor))
    assert context.target is selected and context.step == 83
    assert context.before == 'actual close RGB'


def test_shared_observation_budget_covers_legacy_lift_recovery():
    from pyrualean.interaction_recovery import InteractionRecovery
    control = InteractionRecovery.__new__(InteractionRecovery)
    control.loop = SimpleNamespace(current=state())
    control.loop.current.views_used = 2
    assert control.consume_loop_view()
    assert not control.consume_loop_view()


@pytest.mark.parametrize('method,grip', [('move_to', 0), ('set_gripper', -1)])
def test_failed_motion_pauses_all_dependent_commands_in_coordinated_cell(monkeypatch, method, grip):
    from pyrualean import interaction_recovery as module
    monkeypatch.setattr(module, 'InteractionPerception', lambda *args: object())
    def move(xyz, arm='left', gripper=0):
        raise AssertionError('dependent move executed')
    def close(arm, gripper):
        raise AssertionError('dependent grip executed')
    robo = SimpleNamespace(move_to=move, set_gripper=close, CLOSE=1, OPEN=-1)
    control = module.InteractionRecovery(SimpleNamespace(robo=robo), None)
    control.loop = object()
    control.running = True
    control.pending['left'] = {'reason': 'partial_or_unknown_motion', 'source': {'call': 2}}
    with pytest.raises(module.InteractionReviewRequired):
        if method == 'move_to':
            robo.move_to([0., 0., .8], gripper=grip)
        else:
            robo.set_gripper('left', grip)


def test_numbered_selection_disambiguates_coarse_point_on_background():
    from pyrualean.interaction_observation import choose_instance
    background = np.ones((40, 60), bool)
    target = np.zeros_like(background)
    target[10:20, 20:30] = True
    background[target] = False
    point = [20, 30]  # One pixel outside the target, on the background candidate.
    assert select_mask([background, target], point) == 0
    seen = []
    def ask(images, prompt):
        seen.append(images['cam_head'].shape)
        return {'candidate_number': 9}
    assert choose_instance(np.zeros((40, 60, 3), np.uint8), [background, target], [4, 9],
                           'selected small object', point, ask) == 1
    assert seen == [(40, 60, 3)]
    assert choose_instance(np.zeros((40, 60, 3), np.uint8), [background, target], [4, 9],
                           'selected small object', point, lambda *a: {'candidate_number': 3}) is None


@pytest.mark.parametrize('method,holding', [('set_gripper', False), ('set_gripper', True), ('move_to', True)])
def test_new_closure_never_inherits_previous_lift_confirmation(method, holding):
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    loop.current.identity = 'confirmed'
    loop.new_close_arm = 'left'
    hand = SimpleNamespace(gripper=.3 if holding else 0., tcp_pos=[0., 0., .8])
    loop.robo = SimpleNamespace(CLOSE=1, OPEN=-1, state=lambda: SimpleNamespace(arm=lambda _: hand))
    loop.recovery = SimpleNamespace(perception=SimpleNamespace(closed={}))
    loop.publish = lambda *a, **kw: None
    loop.after(method, {'arm': 'left', 'gripper': 1}, SimpleNamespace(steps_used=1, holding=holding), None)
    assert loop.current.identity == 'unknown'
    assert loop.current.holder == ('left' if holding else None)


def test_shared_native_release_still_enters_release_verification():
    from pyrualean.object_state import ObjectState, object_id
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy, loop.new_close_arm = False, None
    loop.current = state()
    memory = ObjectState()
    loop.current.use_objects(memory)
    loop.current.holder = 'left'
    obj = memory.records[object_id(loop.current, 'source')]
    obj['prediction'] = dict(center_xyz=np.array([0., 0., .8]), surface=None,
                             source_frame=(1, 'rgb'), kind='held_prediction')
    previous_holder = loop.current.holder
    memory.advance({'left':np.eye(4)}, {'left':np.eye(4)}, {'left':1.}, step=8)
    assert loop.current.holder is None
    loop.robo = SimpleNamespace(OPEN=-1, CLOSE=1)
    loop.observer = SimpleNamespace(primitives=SimpleNamespace(env=SimpleNamespace(
        get_status=lambda: {'step':8})))
    loop.publish = lambda *args, **kwargs: None
    verified = []
    loop.verify_release = verified.append
    loop.after('set_gripper', {'arm':'left', 'gripper':-1}, SimpleNamespace(steps_used=4), None,
               previous_holder=previous_holder)
    assert loop.current.released_step == 8
    assert loop.current.result_status == 'release_unverified'
    assert loop.last_release == loop.current.reference
    assert verified == ['left']


@pytest.mark.parametrize('steps,grip,previous_holder,released_step,expected', [
    (4, -1, None, None, [False]),
    (0, -1, None, None, []),
    (4, 0, None, None, []),
    (4, -1, 'left', None, []),
    (4, -1, None, 6, []),
])
def test_normal_approach_consumes_new_geometry_before_contact(
        steps, grip, previous_holder, released_step, expected):
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy, loop.new_close_arm = False, None
    loop.current = state()
    loop.current.target = SimpleNamespace()
    loop.current.released_step = released_step
    loop.robo = SimpleNamespace(OPEN=-1, CLOSE=1)
    loop.observer = SimpleNamespace(primitives=SimpleNamespace(env=SimpleNamespace(
        get_status=lambda: {'step': 8})))
    advanced, measured = [], []
    loop.active_perception = SimpleNamespace(after_action=lambda *args, **kw:
        advanced.append((args[-1], kw['object_may_have_moved'])))
    def refresh(*, semantic=True):
        assert advanced == [(8, False)]
        assert loop.current.measured_step == -1
        measured.append(semantic)
    loop.refresh = refresh
    loop.publish = lambda *args, **kwargs: None
    loop.verify_release = lambda *args: None
    loop.after('move_to', {'arm': 'left', 'gripper': grip},
               SimpleNamespace(steps_used=steps), None, previous_holder=previous_holder)
    assert measured == expected


def test_passage_release_uses_preserved_signed_axis_and_observed_approach():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = state()
    loop.current.identity = 'confirmed'
    loop.current.description = {'relation': 'pass_through'}
    loop.current.approach_axis = np.array([0., 0., 1.])
    loop.current.entry_observed = True
    source = dict(status='ok', kind='axis', xyz_m=[0., 0., .78], axis=[0., 0., 1.], radius_m=.008, sigma_m=.002)
    dest = dict(status='ok', kind='opening', xyz_m=[0., 0., .8], axis=[0., 0., 1.], radius_m=.025, sigma_m=.002)
    loop.refresh = lambda: {'source': source, 'destination': dest}
    assert loop.align('left', release=True) is None
    loop.current.entry_observed = False
    with pytest.raises(InteractionPending, match='release_relation_not_observed'):
        loop.align('left', release=True)


def test_functional_corridor_checks_finger_solids_not_empty_grasp_cavity():
    from pyrualean.interaction_loop import functional_region_clear
    pose = np.eye(4)
    feature = dict(xyz_m=[0., 0., 0.], radius_m=.003, sigma_m=.001, axis=[1., 0., 0.])
    assert functional_region_clear(pose, .05, feature)
    assert not functional_region_clear(pose, .05, {**feature, 'xyz_m': [0., .029, 0.]})
    assert not functional_region_clear(pose, .05, {**feature, 'radius_m': .025})
    assert not functional_region_clear(pose, .05, {**feature, 'xyz_m': [-.08, 0., 0.]})


def test_place_on_uses_measured_support_bounds_without_object_category():
    from pyrualean.interaction_observation import describe
    reply = dict(target='selected irregular object', relation='place_on', reference='raised support',
                 source_feature=dict(description='support contact', kind='plane', extent=None),
                 destination_feature=dict(description='support surface', kind='point', extent=None))
    result = describe({}, 'place the selected object on its support', lambda *args: reply)
    assert result['source_feature']['extent'] == 'lower'
    assert result['destination_feature']['extent'] == 'upper'
    assert result['destination_feature']['kind'] == 'plane'


@pytest.mark.parametrize('drift,expected', [(0., 'relation_confirmed'), (.02, 'release_moving')])
def test_release_requires_distinct_frames_and_stationary_target(drift, expected):
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = state()
    loop.current.description = {'relation': 'place_on'}
    loop.model_calls = 0
    release = SimpleNamespace(tcp_pos=[0., 0., .8])
    hand = SimpleNamespace(tcp_pos=[0., 0., 1.], gripper=1.)
    loop.robo = SimpleNamespace(state=lambda: SimpleNamespace(arm=lambda _: hand))
    loop.scene = SimpleNamespace(released={'left': (None, release, 5)})
    loop.publish = lambda *a, **kw: None
    clock = [10]
    offset = [0.]
    def measure():
        point = [offset[0], 0., .85]
        feature = dict(status='ok', xyz_m=point, sigma_m=.002)
        return {'step': clock[0], 'source': feature, 'destination': feature}
    loop.refresh = measure
    loop.verify_release('left')
    loop.verify_release('left')
    assert len(loop.current.release_observations) == 1
    assert loop.current.result_status != 'relation_confirmed'
    clock[0], offset[0] = 14, drift
    loop.verify_release('left')
    assert loop.current.result_status == expected


def test_visible_surface_does_not_overwrite_native_grasp_height():
    x, y = np.meshgrid(np.linspace(-.02, .02, 9), np.linspace(-.01, .01, 9))
    target = SimpleNamespace(surface=np.c_[x.ravel(), y.ravel(), np.full(x.size, .81)], center=[0., 0., .79])
    proposals = list(grasp_options(target, None, [.004, 0., .825]))
    assert proposals and all(abs(pose[2, 3] - .79) < 1e-8 for pose, _ in proposals)


@pytest.mark.parametrize("vision_fails", [False, True])
def test_unknown_continuation_does_not_block_reliable_native_grasp(vision_fails):
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = state()
    loop.current.description = {'relation': 'pass_through', 'keep_free': 'functional opening'}
    x, y = np.meshgrid(np.linspace(-.02, .02, 9), np.linspace(-.01, .01, 9))
    loop.current.target = SimpleNamespace(surface=np.c_[x.ravel(), y.ravel(), np.full(x.size, .81)],
                                          center=[0., 0., .79], views=2)
    hand = SimpleNamespace(yaw=0., joints=[0.] * 6)
    loop.robo = SimpleNamespace(state=lambda: SimpleNamespace(arm=lambda _: hand))
    loop.scene = SimpleNamespace(plan=lambda *a: ([0.] * 6, 6))
    loop.refresh = lambda: {k: {'status': 'unknown'} for k in ('source', 'destination', 'grasp')}
    if vision_fails:
        loop.refresh = lambda: (_ for _ in ()).throw(RuntimeError('auxiliary vision unavailable'))
    loop.reobserve = lambda *a: (_ for _ in ()).throw(AssertionError('unnecessary camera movement'))
    loop.publish = lambda *a, **kw: None
    loop.observer = SimpleNamespace(primitives=SimpleNamespace(env=SimpleNamespace(get_status=lambda: {'step': 18})))
    contact = loop.choose_grasp('left')
    assert contact['geometry_source'] == 'native'
    np.testing.assert_allclose(contact['xyz_m'], [0., 0., .79])
    assert loop.current.continuation_assessment == 'unknown'
    assert loop.current.requires_restage is None


@pytest.mark.parametrize('relation', ['lift', 'place_on', 'align'])
def test_two_view_native_grasp_runs_geometry_without_part_api_or_extra_move(monkeypatch, relation):
    from pyrualean import interaction_loop as module
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = state()
    loop.current.description = {'relation': relation}
    loop.current.target = SimpleNamespace(views=2)
    loop.active_perception = SimpleNamespace()
    calls = []
    def refresh(*, semantic=True):
        calls.append(semantic)
        return {'source': {'status': 'unknown', 'visible_surface': {
            'status': 'ok', 'xyz_m': [.01, .02, .9]}}}
    loop.refresh = refresh
    loop.observe_missing = lambda *a: pytest.fail('No required part is missing for this grasp')
    loop.publish = lambda *a, **kw: None
    hand = SimpleNamespace(joints=[0.] * 6)
    loop.robo = SimpleNamespace(state=lambda: SimpleNamespace(arm=lambda _: hand))
    pose = np.eye(4)
    pose[:3, 3] = [.05, .06, .79]
    monkeypatch.setattr(module.tools, '_target', lambda *a: (pose, None))
    contact = loop.choose_grasp('left', proposed={'xyz': pose[:3, 3].tolist()})
    assert calls == [False]
    assert contact['geometry_source'] == 'native'
    np.testing.assert_allclose(contact['xyz_m'], pose[:3, 3])


def test_optional_semantic_metadata_cannot_break_native_grasp_preparation():
    from pyrualean.interaction_observation import describe
    answer = dict(target='object', reference='support', relation='place_on',
                  source_feature={'kind': 'plane', 'extent': 'bottom face'},
                  destination_feature={'kind': 'plane', 'extent': ['upper', 'lower']})
    result = describe({}, 'place this object', lambda *args: answer)
    assert result['source_feature']['extent'] == 'lower'
    assert result['destination_feature']['extent'] == 'upper'


def test_native_support_fallback_accepts_occlusion_but_rejects_displacement_and_passage():
    from pyrualean.hosts import robodojo_kinematics as kin
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = state()
    loop.current.description = {'relation': 'place_on'}
    rotation = kin.quat_wxyz(np.eye(3))
    first = SimpleNamespace(tcp_pos=[0., 0., .8], eef_quat=rotation)
    hand = SimpleNamespace(tcp_pos=[.1, 0., .86], eef_quat=rotation, gripper=.3)
    target = SimpleNamespace(center=[0., 0., .8], top_z=.815, views=2)
    reference = SimpleNamespace(center=[.1, 0., .83], top_z=.845, views=2,
                                surface=np.array([[.08,-.02,.845],[.12,.02,.845]]))
    loop.current.reference_target = reference
    loop.recovery = SimpleNamespace(perception=SimpleNamespace(carried={'left': SimpleNamespace(target=target, hand=first)}))
    loop.robo = SimpleNamespace(state=lambda: SimpleNamespace(arm=lambda _: hand))
    evidence = {'association': {'cam_head': {'destination': {'overlap': .8}}}}
    assert loop.native_support_ready('left', evidence)
    assert loop.native_support_ready('left', {})
    assert not loop.native_support_ready('left', {'destination': {'status': 'ok', 'xyz_m': [.16, 0., .845]}})
    hand.tcp_pos = [.14, 0., .86]
    assert not loop.native_support_ready('left', evidence)
    hand.tcp_pos = [.1, 0., .86]
    loop.current.description['relation'] = 'pass_through'
    assert not loop.native_support_ready('left', evidence)


@pytest.mark.parametrize('rotation_only', [False, True])
def test_coarse_transport_or_rotation_is_not_intercepted_as_local_servo(monkeypatch, rotation_only):
    from pyrualean import interaction_loop as module
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    loop.current.holder = 'left'
    loop.current.identity = 'confirmed'
    loop.current.description = {'relation': 'pass_through'}
    loop.current.measurements = {'destination': {'xyz_m': [.1, 0., .9], 'status': 'ok'}}
    hand = SimpleNamespace(gripper=.3, tcp_pos=np.array([0., 0., .9]), joints=[0.] * 6,
                           eef_quat=[1., 0., 0., 0.])
    loop.robo = SimpleNamespace(OPEN=-1, CLOSE=1, KEEP=0,
                                state=lambda: SimpleNamespace(arm=lambda _: hand))
    pose = np.eye(4)
    if rotation_only:
        pose[:2,:2] = [[0., -1.], [1., 0.]]
    monkeypatch.setattr(module.tools, '_target', lambda *a: (pose, (0., 0., 0.)))
    loop.align = lambda *a, **kw: (_ for _ in ()).throw(AssertionError('coarse move intercepted'))
    assert loop.before('move_to', dict(arm='left', gripper=0,
                                      xyz=[0. if rotation_only else .1, 0., .9]))


def test_planner_receipt_keeps_current_geometry_without_repeating_raw_tracks():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.reports = [dict(reason='features_observed', features={'source': {'status': 'ok', 'xyz_m': [1,2,3]},
                      'pixels': {'source': list(range(1000))}}) for _ in range(20)]
    reports = loop.take_reports()
    assert len(reports) == 1 and not loop.reports
    assert reports[0]['features']['source']['xyz_m'] == [1,2,3]
    assert 'pixels' not in reports[0]['features']


def test_inline_close_completes_gripper_stroke_before_dependent_motion():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    loop.current.contact = {'xyz_m': [0., 0., .8]}
    hand = SimpleNamespace(gripper=1., tcp_pos=[0., 0., .8])
    calls = []
    def grip(arm, value):
        calls.append((arm, value))
        return SimpleNamespace(holding=True)
    loop.robo = SimpleNamespace(CLOSE=1, OPEN=-1, set_gripper=grip,
                                state=lambda: SimpleNamespace(arm=lambda _: hand))
    loop.publish = lambda *a, **kw: None
    with pytest.raises(InteractionPending, match='closure_completed_review'):
        loop.before('move_to', dict(arm='left', gripper=1, xyz=[0., 0., .9]))
    assert calls == [('left', 1)]


def test_inline_release_completes_opening_before_withdrawal():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    loop.current.holder = 'left'
    hand = SimpleNamespace(gripper=.3, tcp_pos=[0., 0., .8])
    calls = []
    def open_(arm, value):
        calls.append((arm, value))
        return SimpleNamespace(opening=1.)
    loop.robo = SimpleNamespace(OPEN=-1, CLOSE=1, set_gripper=open_,
                                state=lambda: SimpleNamespace(arm=lambda _: hand))
    loop.publish = lambda *a, **kw: None
    with pytest.raises(InteractionPending, match='release_completed_review'):
        loop.before('move_to', dict(arm='left', gripper=-1, xyz=[0., 0., .9]))
    assert calls == [('left', -1)]


def test_terminal_goal_latch_blocks_release_and_extra_motion_before_robot_read():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    loop.current.terminal_reached = True
    for name, params in [('set_gripper', {'arm': 'left', 'gripper': -1}),
                         ('move_to', {'arm': 'left', 'gripper': 0, 'xyz': [0,0,1]})]:
        with pytest.raises(InteractionPending, match='finish_success'):
            loop.before(name, params)


@pytest.mark.parametrize('identity, expected_finish', [('confirmed', True), ('unknown', False), ('stationary', False)])
@pytest.mark.parametrize('short_lift', [False, True])
def test_terminal_regrasp_requires_identity_and_stops_same_cell(identity, expected_finish, short_lift):
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    loop.current.description = {'terminal_regrasp_lift_m': .05}
    loop.current.regrasp_origin = [0., 0., .8]
    loop.current.holder = 'left'
    loop.new_close_arm = None
    loop.short_lift_pending = 'left' if short_lift else None
    hand = SimpleNamespace(tcp_pos=[0., 0., .87], eef_quat=[1., 0., 0., 0.])
    loop.robo = SimpleNamespace(OPEN=-1, CLOSE=1, state=lambda: SimpleNamespace(arm=lambda a: hand))
    finishes = []
    loop.kit = SimpleNamespace(_finish=lambda value: finishes.append(value))
    loop.publish = lambda *a, **k: None
    call = lambda: loop.after('move_to', {'arm': 'left', 'gripper': 0},
                              SimpleNamespace(steps_used=2), {'status': identity})
    if expected_finish:
        with pytest.raises(InteractionPending, match='completion_review'):
            call()
    elif short_lift:
        with pytest.raises(InteractionPending, match='short_lift_executed_review_identity'):
            call()
    else:
        call()
    assert loop.current.terminal_reached == expected_finish
    assert finishes == []  # A local interaction must reach the whole-task reviewer.


@pytest.mark.parametrize('terminal,relation,identity,review', [
    (True,'lift','confirmed',True), (False,'lift','confirmed',False),
    (True,'place_on','confirmed',False), (True,'lift','unknown',False)])
def test_only_a_confirmed_instruction_endpoint_requests_review(terminal,relation,identity,review):
    loop=InteractionLoop.__new__(InteractionLoop)
    loop.busy=False;loop.current=state();loop.new_close_arm=None;loop.short_lift_pending=None
    loop.current.description={'relation':relation,'terminal_after_relation':terminal}
    hand=SimpleNamespace(tcp_pos=[0.,0.,.9],eef_quat=[1.,0.,0.,0.])
    loop.robo=SimpleNamespace(OPEN=-1,CLOSE=1,state=lambda:SimpleNamespace(arm=lambda a:hand))
    loop.publish=lambda *a,**k:None
    call=lambda:loop.after('move_to',{'arm':'left','gripper':0},SimpleNamespace(steps_used=2),{'status':identity})
    if review:
        with pytest.raises(InteractionPending,match='completion_review'):call()
    else:call()
    assert loop.current.terminal_reached==review


def test_missing_reference_repairs_only_owner_not_target_or_relation():
    from pyrualean.interaction_observation import describe
    first = dict(target='selected part', reference=None, relation='pass_through',
                 source_feature={'kind': 'axis'}, destination_feature={'kind': 'opening'})
    answers = iter([first, dict(reference='fixture around opening', reference_xy=[500, 400],
                                target='wrong object', relation='lift')])
    result = describe({}, 'put selected part through opening', lambda *a: next(answers))
    assert result['target'] == 'selected part'
    assert result['relation'] == 'pass_through'
    assert result['reference'] == 'fixture around opening'


def test_invisible_reference_is_not_invented():
    from pyrualean.interaction_observation import describe
    answers = iter([dict(target='part', relation='align', reference=None,
                         source_feature={'kind': 'axis'}, destination_feature={'kind': 'axis'}),
                    {'reference': None}])
    with pytest.raises(ValueError, match='visually selected reference'):
        describe({}, 'align', lambda *a: next(answers))


@pytest.mark.parametrize('incorrect_relation', ['lift', 'place_on'])
def test_lift_with_destination_is_resolved_before_contact_planning(incorrect_relation):
    from pyrualean.interaction_observation import describe
    replies = iter([dict(target='selected part', reference=None, relation=incorrect_relation,
                         source_feature={'kind': 'point'}, destination_feature={'kind': 'opening'}),
                    dict(relation='pass_through', reference='fixture', reference_xy=[400, 300],
                         source_feature={'kind': 'axis'}, destination_feature={'kind': 'opening'})])
    result = describe({}, 'enter the opening then release', lambda *a: next(replies))
    assert result['target'] == 'selected part'
    assert result['relation'] == 'pass_through' and result['reference'] == 'fixture'
    assert result['source_feature']['kind'] == 'axis'


def test_unconfirmed_large_transport_executes_only_short_lift(monkeypatch):
    from pyrualean import interaction_loop as module
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    loop.current.holder = 'right'
    hand = SimpleNamespace(gripper=.3, tcp_pos=np.array([.2, -.1, .8]), joints=[0.] * 6,
                           eef_quat=[1., 0., 0., 0.], pitch=90., yaw=0., roll=0.)
    loop.robo = SimpleNamespace(OPEN=-1, CLOSE=1, KEEP=0,
                                state=lambda: SimpleNamespace(arm=lambda _: hand))
    loop.recovery = SimpleNamespace(perception=SimpleNamespace(
        closed={'right': (SimpleNamespace(target=object(), hand=hand), True, 'set_gripper')}))
    loop.publish = lambda *a, **kw: None
    monkeypatch.setattr(module.tools, '_target', lambda *a: (np.eye(4), (0., 0., 0.)))
    params = dict(arm='right', gripper=0, xyz=[.1, .1, 1.0])
    assert loop.before('move_to', params)
    assert np.allclose(params['xyz'], [.2, -.1, .855])
    assert params['pitch'] == 90.
    assert loop.current.identity != 'confirmed'
    assert loop.short_lift_pending == 'right'


def test_visual_localization_cannot_replace_instructed_contact_relation():
    from pyrualean.interaction_observation import describe
    intent = dict(relation='pass_through', source_feature={'kind': 'axis', 'description': 'active end'},
                  destination_feature={'kind': 'opening', 'description': 'aperture'})
    visual = dict(target='selected part', relation='lift', reference='fixture',
                  source_feature={'kind': 'point'}, destination_feature={'kind': 'point'})
    result = describe({}, 'enter opening', lambda *a: visual, intent=intent)
    assert result['relation'] == 'pass_through'
    assert result['destination_feature']['kind'] == 'opening'
    assert result['source_feature']['description'] == 'active end'


def test_native_selection_fallback_retains_resolved_instruction():
    loop = InteractionLoop.__new__(InteractionLoop)
    target = SimpleNamespace(query='selected part', center=[.1, .2, .8], views=2, step=0)
    loop.recovery = SimpleNamespace(perception=SimpleNamespace(targets=[(target, 'rgb')]))
    loop.sequence = 0
    loop.instruction = 'enter an opening'
    loop.intent = dict(relation='pass_through', source_feature={'kind': 'axis'},
                       destination_feature={'kind': 'opening'})
    loop.publish = lambda *a, **kw: None
    assert loop.adopt_native_selection({'xyz': [.1, .2, .9]})
    assert loop.current.target is target
    assert loop.current.description['relation'] == 'pass_through'
    assert loop.current.description['destination_feature']['kind'] == 'opening'


@pytest.mark.parametrize('scope,identity,ambiguous,expected', [
    ('any_matching', 'selected', False, True), ('specific', 'selected', False, False),
    ('any_matching', 'confirmed', False, False), ('any_matching', 'selected', True, False)])
def test_executor_choice_binds_only_unambiguous_permitted_instance_before_grasp(scope, identity, ambiguous, expected):
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.busy = False
    loop.current = state()
    old = SimpleNamespace(center=(-.2, 0., .8), top_z=.82)
    loop.current.target = old
    loop.current.identity = identity
    loop.selection_scope = scope
    loop.intent = {'object_query': 'matching part'}
    targets = []
    loop.recovery = SimpleNamespace(perception=SimpleNamespace(targets=targets))
    loop.kit = SimpleNamespace(evidence_adapter=SimpleNamespace(_ground_for_perception=lambda *a:
        SimpleNamespace(result={'binding_ids': ['live'], 'candidates': [{'number': 1}, {'number': 2}]})))
    def locate(binding, number):
        xyz = (.2 if number == 1 else .21 if ambiguous else -.2, 0., .8)
        target = SimpleNamespace(query='matching part', center=xyz, top_z=.82, step=5)
        targets.append((target, 'fresh RGB'))
        return SimpleNamespace(found=True, center_xyz=xyz, views=2)
    loop.robo = SimpleNamespace(locate_candidate=locate)
    loop.current.measurements = {'old_target': True}
    loop.current.measured_step = 5
    loop.publish = lambda *a, **kw: None
    assert loop.bind_approach_instance([.2, 0., .8]) is expected
    if expected:
        assert loop.current.binding['candidate_number'] == 1
        assert loop.current.binding['source'] == 'executor_approach_live_RGB'
        assert loop.bound_staging == 'fresh RGB' and not loop.current.measurements
        assert loop.current.measured_step == -1
    else:
        assert loop.current.target is old


def test_numbered_choice_cannot_switch_a_precisely_selected_instance():
    from pyrualean.interaction_observation import choose_instance
    left = np.zeros((60, 100), bool)
    right = left.copy()
    left[10:30, 10:30] = True
    right[10:30, 70:90] = True
    assert choose_instance(np.zeros((60, 100, 3), np.uint8), [left, right], [1, 2],
                           'same selected object', [20, 80], lambda *a: {'candidate_number': 1}) is None
    assert choose_instance(np.zeros((60, 100, 3), np.uint8), [left, right], [1, 2],
                           'same selected object', [20, 80], lambda *a: {'candidate_number': 2}) == 1


@pytest.mark.parametrize('value,valid', [({'target': 'one'}, True), ([{'target': 'one'}], True),
                                       ([], False), ([{'target': 'a'}, {'target': 'b'}], False)])
def test_structured_visual_answer_requires_one_unambiguous_object(monkeypatch, value, valid):
    import json
    from pyrualean import openai_stream
    from pyrualean.interaction_observation import ask_frames
    for key in ('PYRUALEAN_MODEL', 'OPENAI_API_KEY', 'PYRUALEAN_BASE_URL'):
        monkeypatch.setenv(key, 'test')
    monkeypatch.setattr(openai_stream, 'streaming_transport', lambda *a:
                        lambda *a: (200, {'choices': [{'message': {'content': json.dumps(value)}}]}))
    if valid:
        assert ask_frames({}, 'test') == {'target': 'one'}
    else:
        with pytest.raises(ValueError, match='one interaction observation object'):
            ask_frames({}, 'test')


@pytest.mark.parametrize('visible_after_move', [True, False])
def test_preclose_missing_identity_moves_observer_without_replacing_native_grasp(monkeypatch, visible_after_move):
    from pyrualean import interaction_loop as module
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = state()
    loop.observer = SimpleNamespace(primitives=object())
    loop.bound_staging = 'old image'
    loop.publish = lambda *a, **kw: None
    moved = []
    loop.reobserve = lambda arm, **kw: moved.append((arm, kw['observer_arm'])) or True
    monkeypatch.setattr(module.tools, '_obs', lambda _: 'fresh image')
    monkeypatch.setattr(module.sam3_grasp, 'frozen_surface', lambda *a:
                        (np.ones((20, 3)), {}) if moved and visible_after_move else (None, {}))
    if visible_after_move:
        loop.ensure_identity_reference('left')
        assert loop.bound_staging == 'fresh image'
    else:
        loop.ensure_identity_reference('left')
        assert loop.bound_staging == 'old image'
    assert moved == [('left', 'right')]
