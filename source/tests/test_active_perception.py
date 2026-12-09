from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pyrualean.active_perception import (
    ActivePerception, view_score,
)
from pyrualean.interaction_state import InteractionState
from pyrualean.object_state import ObjectState, feature_id, object_id
from pyrualean.interaction_loop import InteractionLoop
from pyrualean.openvl_geometry import calibrated_view


def camera(x=0., z=1.2):
    pose = np.eye(4)
    pose[:3, 3] = [x, 0, z]
    return calibrated_view(dict(shape=[480, 640], intrinsic_matrix=[[350, 0, 320], [0, 350, 240], [0, 0, 1]],
                                extrinsic_matrix=pose.tolist()))


def state(name='one'):
    s = InteractionState(name, 'align selected object', {}, {'binding_id': name},
                         NS(center=[0., 0., .8], query='object', top_z=.82))
    s.reference_target = None
    return s


def measured(x=0., step=1, evidence='rgb1'):
    return dict(status='observed', step=step, evidence_id=evidence,
                source=dict(status='ok', xyz_m=[x, 0., .8], sigma_m=.004, kind='point'),
                destination=dict(status='unknown'))


def test_last_good_measurement_is_replaced_without_fusion_or_extra_confirmation():
    loop, s = ActivePerception({}), state()
    loop.update(s, measured(), 1)
    loop.update(s, measured(.1, 2, 'new'), 2)
    record = loop.objects.latest(object_id(s, 'source'), feature_id({}), 2)
    assert record['xyz_m'][0] == .1 and record['sigma_m'] == .004


def test_duplicate_and_old_images_do_not_refresh_measurement_time():
    loop, s = ActivePerception({}), state()
    loop.update(s, measured(), 1)
    loop.update(s, measured(step=8), 8)
    loop.update(s, measured(step=0, evidence='old'), 0)
    record = loop.objects.latest(object_id(s, 'source'), feature_id({}), 8)
    assert record['observed_step'] == 1
    assert loop.objects.latest(object_id(s, 'source'), feature_id({}), 100) is None


def test_occlusion_keeps_last_good_geometry_without_overwriting_unknown():
    loop, s = ActivePerception({}), state()
    loop.update(s, measured(), 1)
    packet = dict(status='observed',step=2,evidence_id='occluded',source=dict(status='unknown'))
    loop.update(s, packet, 2)
    feature = loop.receipt(s, 2)['objects'][0]['features'][0]
    assert feature['status'] == 'unknown' and feature['last_reliable']['observed_step'] == 1
    assert packet['source']['status'] == 'unknown'
    np.testing.assert_allclose(loop.planning_points(s, packet, 2), [[0,0,.8]])


def test_stale_packet_does_not_become_a_current_observation():
    loop, s = ActivePerception({}), state()
    s.target = None
    loop.update(s, measured(step=1), 2)
    assert loop.planning_points(s, measured(step=1), 2) == []
    loop.update(s, measured(), 1)
    assert len(loop.planning_points(s, measured(step=1), 2)) == 1
    assert loop.planning_points(s, measured(step=1), 100) == []


def test_simple_view_score_rewards_parallax_and_checks_image_visibility():
    points = [np.array([0.,0.,.8])]
    same, side = camera(), camera(.20)
    assert view_score(side, points, same.pos) > view_score(same, points, same.pos)
    assert view_score(camera(2.), points, same.pos) is None


def test_each_missing_question_gets_one_automatic_observation():
    loop, s = ActivePerception({}), state()
    before = dict(status='observed',step=1,evidence_id='a',source=dict(status='unknown'))
    points, camera_view = [np.array([0.,0.,.8])], camera()
    question = loop.question(s, before)
    assert loop.view_score(s, camera_view, points, camera_view.pos, question) is not None
    loop.note_view(s, camera_view, before, before, question, points, s.identity)
    assert loop.view_score(s, camera(.10), points, camera_view.pos, question) is None
    loop.after_action(s, None, 2)
    assert not loop.attempted(loop.question(s, before))


def test_refresh_cache_separates_instances_and_changed_feature_requests():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.active_perception = ActivePerception({})
    loop.publish = lambda *args, **kwargs: None
    calls = []
    def read(s):
        calls.append(s.reference)
        return measured(x=.01*len(calls), step=7, evidence=str(len(calls)))
    loop.observer = NS(primitives=NS(env=NS(get_status=lambda: {'step': 7})), measure=read)
    loop.current = state('a')
    first = loop.refresh()
    assert loop.refresh() is first and calls == ['a']
    loop.current = state('b')
    second = loop.refresh()
    assert second is not first and calls == ['a', 'b']
    loop.current.description = {'source_feature': {'kind': 'tip'}}
    loop.refresh()
    assert calls == ['a', 'b', 'b']


def test_geometry_only_cache_does_not_suppress_a_later_part_request():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.active_perception = ActivePerception({})
    loop.publish = lambda *args, **kwargs: None
    calls = []
    def read(s, *, semantic=True):
        calls.append(semantic)
        return measured(step=7, evidence='same-image')
    loop.observer = NS(primitives=NS(env=NS(get_status=lambda: {'step': 7})), measure=read)
    loop.current = state('a')
    first = loop.refresh(semantic=False)
    assert loop.refresh(semantic=False) is first and calls == [False]
    second = loop.refresh()
    assert second is not first and calls == [False, True]
    assert loop.refresh() is second
    assert loop.refresh(semantic=False) is second and calls == [False, True]


@pytest.mark.parametrize('enabled,expected_high', [(False, True), (True, False)])
@pytest.mark.parametrize('review', [False, True])
def test_reobserve_ranks_native_and_other_candidates_together(monkeypatch, enabled, expected_high, review):
    from pyrualean import interaction_loop as module, precision_execution
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.current = s = state()
    s.measurements = measured()
    loop.busy = False
    loop.active_perception = ActivePerception({}) if enabled else None
    if enabled:
        loop.active_perception.view_score = lambda state, view, *args: 1. if view.pos[2] > 1.2 else 10.
    hand = NS(gripper=1., tcp_pos=np.array([0., -.3, 1.]), eef_pos=[0., -.3, 1.],
              eef_quat=[1., 0, 0, 0], joints=[0.]*6, yaw=0.)
    robot = NS(arm=lambda arm: hand)
    loop.robo = NS(state=lambda: robot, OPEN='open')
    loop.observer = NS(primitives=NS(env=NS(get_status=lambda: {'step': 7})))
    loop.publish = lambda *args, **kwargs: None
    refreshed = []
    def refresh(*, semantic=True):
        assert commands, 'A fresh measurement must follow the camera motion'
        refreshed.append(semantic)
        return s.measurements
    loop.refresh = refresh
    commands = []
    loop.scene = NS(spare=lambda: 100, plan=lambda *a: ([], 1),
                    move_pose=lambda arm, pose, gripper: commands.append(pose.copy()) or True)
    monkeypatch.setattr(module.tools, '_obs', lambda _: {})
    monkeypatch.setattr(module.tools, '_shown', lambda _: {})
    monkeypatch.setattr(module.sight, 'robot_pixels', lambda *a, **k: np.zeros((480, 640), bool))
    def view(pose):
        def project(points):
            points = np.asarray(points)
            return tuple(np.full(points.shape[:-1], v) for v in (200., 300., .4))
        return NS(pos=np.asarray(pose[:3]), shape=(480, 640), project=project)
    monkeypatch.setattr(module.sight, 'wrist_view', view)
    def pose(xyz, seed, roll):
        result = np.eye(4)
        result[:3, 3] = xyz
        return result
    monkeypatch.setattr(module, 'observer_pose', pose)
    monkeypatch.setattr(module, 'observation_score', lambda *a: 10.)
    monkeypatch.setattr(precision_execution, 'select_wrist_pose', lambda *a, **k: ([0., -.3, 1.4], 90., 0.))
    kwargs = {'review_question': 'Resolve the selected instance'} if review else {}
    assert loop.reobserve('right', **kwargs)
    assert (commands[0][2, 3] > 1.2) == expected_high
    assert len(commands) == 1
    assert refreshed == ([not review] if enabled or not review else [])
    if enabled:
        assert not loop.reobserve('right', **kwargs)
        assert len(commands) == 1
        assert len(refreshed) == 1


def test_dino_and_memory_can_share_single_interaction_coordinator():
    from pathlib import Path
    import json
    from pyrualean.ablation_v17 import validate_options
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root/'validation/interaction-recovery/config-interaction-loop.json').read_text())
    config['openvl']['config'] = str(root/'source/integrations/migrations/openvl/capabilities_visual.yml')
    config.update(part_dinov2_assets='/local/models', part_dinov2_device='cuda', active_perception={})
    validate_options(config)
    config.pop('active_perception')
    with pytest.raises(ValueError, match='explicit active_perception'):
        validate_options(config)


def test_planner_receives_compact_memory_without_turning_prior_into_observation():
    loop = InteractionLoop.__new__(InteractionLoop)
    memory, s = ActivePerception({}), state()
    memory.update(s, measured(), 1)
    loop.reports = [dict(reason='active_view', features={'source': {'status': 'unknown'}},
                         perception_memory=memory.receipt(s, 2))]
    result = loop.take_reports()[-1]
    assert result['features']['source']['status'] == 'unknown'
    assert result['perception_memory']['objects'][0]['instance_id'] == object_id(s, 'source')
    assert 'identity_history' not in result['perception_memory']


def test_native_harness_installs_dino_memory_and_one_action_coordinator(tmp_path, monkeypatch):
    """Exercise real install order with the repository's RGB robot fixture."""
    from pyrualean.arms import ArmToolkit
    from pyrualean import part_grounding
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.migrations import configure_migration
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
    from tests.test_openvl_locate_candidate import CONFIG, colour

    scene = colour.Scene([colour.CUBE])
    toolkit = NativeToolkit(scene, colour.Segmenter(scene), tmp_path/'native', colour_only=True)
    robot = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives='no-vla')
    kit = ArmToolkit(robot, arm='cells', workspace=tmp_path/'workspace', images='on-demand', feedback='pure')
    created = []
    original = part_grounding.Dinov2CubeLocator
    def locator(*args, **kwargs):
        obj = original(*args, **kwargs)  # lazy construction; no fake pretrained inference
        created.append(obj)
        return obj
    monkeypatch.setattr(part_grounding, 'Dinov2CubeLocator', locator)
    config = dict(kind='v17_ablation', profile='fusion',
                  openvl=dict(enabled=True, config=str(CONFIG)),
                  part_dinov2_assets=str(tmp_path/'assets'), part_dinov2_device='cuda',
                  outcome_verification=True, precision_execution=True, precision_active_view=True,
                  contact_execution=True, interaction_recovery=True, scene_adaptation=True,
                  interaction_loop=True, active_perception={})
    configure_migration(kit, config, task='Align the selected object', initial_images={})
    harness = kit.general_harness
    recovery = harness.interaction_recovery
    loop = recovery.loop
    assert loop.precision is recovery.precision is harness.precision_execution
    assert loop.scene is recovery.scene and loop.active_perception is not None
    assert created[0].device == 'cuda'
    assert loop.observer.primitives.instance_geometry is loop.active_perception.objects
    assert loop.observer.primitives.visible_matcher.features is created[0].features
    assert kit.evidence_adapter.selected_part_locator(None, None, {}, None, None, None) is None
    assert callable(kit.evidence_adapter.selected_part_locator)
    assert kit._globals['prepare_interaction'].__self__ is loop
    assert callable(kit._globals['locate_candidate_part'])
    loop.current = state()
    step = scene.get_status()['step']
    monkeypatch.setattr(loop.observer, 'measure', lambda _: measured(step=step))
    loop.refresh()
    delivered = loop.active_perception.objects.latest(object_id(loop.current, 'source'), feature_id({}), step)
    assert delivered['observed_step'] == step and scene.step_count == 0
    assert loop.current._objects is loop.observer.primitives.instance_geometry


def test_unknown_auxiliary_geometry_allows_native_action_after_one_look():
    loop=InteractionLoop.__new__(InteractionLoop)
    loop.active_perception=ActivePerception({})
    loop.current=s=state()
    s.identity='confirmed';s.description={'relation':'pass_through'}
    loop.refresh=lambda: dict(source=dict(status='unknown'), destination=dict(status='unknown'))
    attempts=[];reports=[]
    loop.reobserve=lambda arm: attempts.append(arm) or False
    loop.publish=lambda reason,**kw: reports.append(reason)
    assert loop.align('right') is None
    assert attempts==['right']
    assert reports[-1]=='contact_features_unresolved_native_action_preserved'


def missing_loop():
    loop = InteractionLoop.__new__(InteractionLoop)
    loop.active_perception = ActivePerception({})
    loop.current = s = state()
    s.reference_target = NS(instance_id='support', center=[.1,0,.8])
    s.identity = 'confirmed'
    s.description = {'relation':'place_on'}
    s.measurements = dict(status='observed', step=1, evidence_id='old',
                          source=dict(status='unknown'), destination=dict(status='unknown'))
    loop.refresh = lambda: s.measurements
    loop.publish = lambda *args, **kwargs: None
    return loop


def test_missing_parts_get_one_look_before_native_release_fallback():
    loop = missing_loop()
    calls = []
    loop.reobserve = lambda arm: calls.append('look') or False
    loop.native_support_ready = lambda arm, packet: calls.append('native') or True
    assert loop.align('left', release=True) is None
    assert calls == ['look','native']


def test_failed_release_observation_is_not_retried_without_object_motion():
    loop = missing_loop()
    s = loop.current
    s.released_step = 1
    hand = NS(tcp_pos=[0,0,1.], gripper=1.)
    loop.robo = NS(state=lambda:NS(arm=lambda _:hand))
    loop.scene = NS(released={'left':(s.target,NS(tcp_pos=[0,0,.8]),1)})
    loop.model_calls = 0
    loop.record_relation = lambda *args, **kwargs: None
    looks = []
    loop.reobserve = lambda arm: looks.append(arm) or False
    loop.verify_release('left')
    loop.active_perception.after_action(s, None, 5)  # Empty wrist withdrawal, same release.
    loop.verify_release('left')
    assert looks == ['left'] and s.result_status == 'release_unverified'
    s.released_step = 10  # A later release is a new question.
    loop.verify_release('left')
    assert looks == ['left', 'left']


def test_successful_reobservation_supplies_the_action_without_extra_confirmation():
    loop = missing_loop()
    loop.current.released_step = 1
    def look(arm):
        loop.current.measurements = dict(status='observed',step=2,evidence_id='new',
            source=dict(status='ok',xyz_m=[0,0,.8]), destination=dict(status='ok',xyz_m=[0,0,.8]))
        return True
    loop.reobserve = look
    packet = loop.observe_missing('left')
    assert packet is loop.current.measurements and packet['evidence_id'] == 'new'
    loop.reobserve = lambda _: pytest.fail('Complete geometry must not trigger another look')
    assert loop.observe_missing('left') is packet


def test_single_release_observation_reports_relation_without_claiming_stability():
    loop=InteractionLoop.__new__(InteractionLoop)
    loop.current=s=state()
    loop.active_perception=ActivePerception({})
    s.description={'relation':'place_on'}
    release=NS(tcp_pos=[0.,0.,.85])
    hand=NS(tcp_pos=[0.,0.,1.],gripper=1.)
    loop.scene=NS(released={'right':(s.target,release,5)})
    loop.robo=NS(state=lambda:NS(arm=lambda _:hand))
    loop.model_calls=0
    feature=dict(status='ok',xyz_m=[0.,0.,.85],sigma_m=.004)
    loop.refresh=lambda:dict(status='observed',step=10,evidence_id='rgb10',source=feature,destination=feature)
    loop.publish=lambda *a,**k:None
    loop.verify_release('right')
    assert s.result_status=='relation_observed'
    assert not s.release_observations
    evidence=loop.active_perception.receipt(s,10)['objects'][0]['verification'][0]
    assert evidence['stability']=='not_tested' and not evidence['usable_for_success']


def test_observer_failure_becomes_feedback_without_an_automatic_retry():
    loop=InteractionLoop.__new__(InteractionLoop)
    loop.current=state();loop.active_perception=ActivePerception({})
    calls=[]
    def fail(_):
        calls.append(1)
        raise RuntimeError('vision service unavailable')
    loop.observer=NS(primitives=NS(env=NS(get_status=lambda:{'step':3})),measure=fail)
    loop.publish=lambda *a,**k:None
    result=loop.refresh()
    assert result['status']=='unknown' and result['reason']=='observer_unavailable'
    assert loop.refresh() is result
    assert len(calls)==1
