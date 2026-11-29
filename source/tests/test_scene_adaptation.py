from types import SimpleNamespace

import numpy as np

from pyrualean import interaction_recovery as recovery
from pyrualean.arms import ArmResult
from pyrualean.scene_adaptation import pose, regrasp_goal


def clearance_scene():
    from pyrualean.scene_adaptation import SceneAdaptation
    from pyrualean.hosts import robodojo_kinematics as kin
    from pyrualean.sam3_grasp import GraspTarget
    scene = SceneAdaptation.__new__(SceneAdaptation)
    hand = SimpleNamespace(tcp_pos=np.array([0.,0.,.8]), eef_quat=kin.quat_wxyz(kin.orientation(90,90,0)),
                           pitch=90, yaw=90, roll=0)
    points = np.array([[x,y,.815] for x in np.linspace(-.015,.015,10) for y in np.linspace(-.015,.015,10)])
    target = GraspTarget('source','cam_head',0,(0.,0.,.8),.815,points,views=2,width=.03,instance_id='s')
    ref = GraspTarget('reference','cam_head',10,(.1,.1,.8),.815,points,instance_id='r')
    scene.perception = SimpleNamespace(carried={'left':SimpleNamespace(target=target,hand=hand)},targets=[(ref,None)])
    scene.robo = SimpleNamespace(state=lambda:SimpleNamespace(arm=lambda arm:hand))
    scene.primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda:{'step':10}))
    scene.recovery = SimpleNamespace(phases=SimpleNamespace(event=lambda *a,**k:None))
    scene.next_operations = {}
    return scene, SimpleNamespace(instance_id='r',center_xyz=(.1,.1,.8))


def test_planned_reference_selects_facing_surface_without_world_axis_rule():
    scene, ref = clearance_scene()
    for destination, expected in [([.1,.067,.8],[0,1,0]),([.067,.1,.8],[1,0,0])]:
        result = scene.reserve_clearance('left',ref,destination)
        assert result['status']=='bound'
        region = result['region']
        np.testing.assert_allclose(region['axis'],expected,atol=1e-10)
        np.testing.assert_allclose(np.subtract(region['xyz_m'],[0,0,.8]),.015*np.array(expected),atol=1e-10)
        assert region['reference_instance_id']=='r' and region['instance_id']=='s'
        assert scene.next_operations['left']['held']


def test_unobserved_clearance_direction_does_not_reuse_an_old_constraint():
    scene, ref = clearance_scene()
    scene.reserve_clearance('left',ref,[.1,.067,.8])
    result=scene.reserve_clearance('left',ref,[.1,.1,.7])
    assert result['status']=='unresolved'
    assert 'left' not in scene.next_operations


def test_reference_must_be_distinct_bound_and_current():
    import pytest
    from dataclasses import replace
    scene, ref = clearance_scene()
    for identity in ('s',None,'invented'):
        with pytest.raises(ValueError):
            scene.reserve_clearance('left',SimpleNamespace(instance_id=identity),[.1,.067,.8])
    target,_=scene.perception.targets[0]
    scene.perception.targets=[(replace(target,step=9),None)]
    with pytest.raises(ValueError,match='Reobserve'):
        scene.reserve_clearance('left',ref,[.1,.067,.8])


def test_contact_pixel_is_not_a_depth_measurement_and_cannot_select_another_object():
    import pytest
    scene, located = clearance_scene()
    scene.contact_regions = {}
    mask = np.zeros((20,20),dtype=bool)
    mask[5:10,5:10] = True
    robot = np.zeros_like(mask)
    robot[6,6] = True
    view = SimpleNamespace(on_plane=lambda r,c,z:(np.array([[.1,.1]]),np.array([True])))
    scene.fresh_mask = lambda target,camera: ((view,mask,robot),{'native_step':10})
    result = scene.select_contact('left',located,pixel_rc=[8,8])
    assert result['depth_measured'] is False
    assert scene.contact_regions['left']['status']=='seed'
    for pixel in ([1,1],[6,6],[25,8]):
        with pytest.raises(ValueError,match='outside'):
            scene.select_contact('left',located,pixel_rc=pixel)
        assert 'left' not in scene.contact_regions
    result=scene.select_contact('left',located)
    assert result['status']=='native_contact'
    assert 'left' not in scene.contact_regions


def test_execution_boundary_infers_and_grounds_one_constraint_per_grasp(monkeypatch):
    from pyrualean import instruction_grounding
    from pyrualean.hosts import robodojo_tools as tools, robodojo_kinematics as kin
    scene, reference = clearance_scene()
    scene.operation_requests=set()
    scene.recovery.adaptation=[]
    scene.recovery.kit=SimpleNamespace(general_harness=SimpleNamespace(task='Place beside the reference'))
    scene.robo.locate=lambda query, camera: reference
    monkeypatch.setattr(tools,'_obs',lambda p:{'vision':{'cam_head':{'color':np.zeros((20,20,3),dtype=np.uint8)}}})
    calls=[]
    def infer(*args):
        calls.append(args)
        # A semantic guess at the sign must not override calibrated geometry.
        return {'relation':'separation','reference':'visible reference','direction_world':[0,-1,0]}
    monkeypatch.setattr(instruction_grounding,'continuation',infer)
    target=scene.perception.carried['left'].target
    goal=pose([.1,.067,.9],kin.orientation(90,90,0))
    scene.infer_continuation('left',target,goal)
    scene.infer_continuation('left',target,goal)
    assert len(calls)==1
    assert scene.recovery.adaptation[0]['status']=='bound'
    assert scene.next_operations['left']['region']['reference_instance_id']=='r'
    np.testing.assert_allclose(scene.next_operations['left']['region']['axis'],[0,1,0],atol=1e-9)


def test_unresolved_semantic_relation_cannot_install_a_constraint(monkeypatch):
    from pyrualean import instruction_grounding
    from pyrualean.hosts import robodojo_tools as tools
    scene, _ = clearance_scene()
    scene.operation_requests=set()
    scene.recovery.adaptation=[]
    scene.recovery.kit=SimpleNamespace(general_harness=SimpleNamespace(task='Transfer the held object'))
    monkeypatch.setattr(tools,'_obs',lambda p:{'vision':{'cam_head':{'color':np.zeros((20,20,3),dtype=np.uint8)}}})
    monkeypatch.setattr(instruction_grounding,'continuation',lambda *a:{'relation':'unresolved'})
    scene.infer_continuation('left',scene.perception.carried['left'].target,np.eye(4))
    assert scene.next_operations=={}
    assert scene.recovery.adaptation[0]['status']=='unresolved'


def test_regrasp_preserves_the_same_object_goal():
    old = pose([-.35, -.1, .8], np.eye(3))
    quarter_turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    new = pose([-.35, -.08, .8], quarter_turn)
    requested = pose([-.25, -.2, .95], quarter_turn)
    object_pose = pose([-.36, -.09, .8], np.eye(3))
    alternate = regrasp_goal(requested, old, new)
    np.testing.assert_allclose(alternate @ np.linalg.solve(new, object_pose),
                              requested @ np.linalg.solve(old, object_pose))


def test_actual_move_consumes_new_contact_and_stops_after_changed_grasp(monkeypatch):
    def move(xyz, arm="left", gripper=0):
        sent.append(xyz)
        return SimpleNamespace(steps_used=1)

    def execute(code):
        try:
            robo.move_to([0., -.1, .8])
        except recovery.InteractionReviewRequired as exc:
            return ArmResult({"exception": f"InteractionReviewRequired: {exc}"})
        return ArmResult({})

    sent = []
    robo = SimpleNamespace(move_to=move, set_gripper=lambda arm, gripper: None,
                           CLOSE=1, OPEN=-1, _ledger=SimpleNamespace(records=[]))
    dummy = SimpleNamespace(closed={}, before=lambda *a: None, after=lambda *a: None, take_reports=lambda: [])
    monkeypatch.setattr(recovery, "InteractionPerception", lambda *a: dummy)
    events = []
    controller = recovery.InteractionRecovery(SimpleNamespace(robo=robo),
                                               SimpleNamespace(event=lambda kind, **kw: events.append((kind, kw))))
    controller.scene = SimpleNamespace(
        prepare_contact=lambda p: {"status": "contact_updated", "after_xyz_m": [.01, -.1, .8]})
    result = controller.execute(execute, "", {"goal": "same-goal"})
    assert sent == [[.01, -.1, .8]]
    assert result.result["scene_adaptation"][0]["goal"] == "same-goal"

    controller.scene = SimpleNamespace(
        prepare_contact=lambda p: None,
        continue_transport=lambda p: {"status": "continuation_reached"})
    result = controller.execute(execute, "", {"goal": "same-goal"})
    assert len(sent) == 1
    assert result.result["scene_adaptation"][0]["status"] == "continuation_reached"
    assert "exception" not in result.result
    assert [kind for kind, _ in events] == ["scene_adaptation", "scene_adaptation"]


def test_only_verified_stationary_release_becomes_a_height_target(monkeypatch):
    start, hand = object(), object()
    carried = {"left": start}
    result = SimpleNamespace(steps_used=3, opening=1., truncated=False)
    robo = SimpleNamespace(move_to=lambda xyz, arm, gripper: result, set_gripper=lambda arm, gripper: result,
                           state=lambda: SimpleNamespace(arm=lambda arm: hand),
                           CLOSE=1, OPEN=-1, _ledger=SimpleNamespace(records=[]))
    perception = SimpleNamespace(carried=carried, before=lambda *args: None,
                                 after=lambda name, arm, grip, *args: carried.pop(arm, None))
    monkeypatch.setattr(recovery, "InteractionPerception", lambda *args: perception)
    control = recovery.InteractionRecovery(SimpleNamespace(robo=robo), None)
    seen = []
    control.scene = SimpleNamespace(released={}, record_release=lambda *args: seen.append(args),
                                    prepare_contact=lambda params: None, continue_transport=lambda params: None)
    control.running = True
    robo.set_gripper("left", robo.OPEN)
    robo.set_gripper("left", robo.OPEN)
    carried["left"] = start
    robo.move_to([0., 0., .9], "left", robo.OPEN)
    assert seen == [("left", start, hand)]


def test_placed_view_budget_cannot_reset_through_direct_calls():
    from pyrualean.scene_adaptation import SceneAdaptation
    scene = SceneAdaptation.__new__(SceneAdaptation)
    scene.primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: {'step': 100}))
    scene.released = {'left': (None, None, 40)}
    scene.placed_sessions = {('left', 40): dict(observations=[], visited=[], sources=[], attempts=3)}
    scene.recovery = SimpleNamespace(adaptation=[], phases=SimpleNamespace(event=lambda *a, **k: None))
    for _ in range(3):
        result = scene.measure_placed_target('left')
        assert result['status'] == 'view_budget_exhausted'
        assert result['before_native_step'] == result['after_native_step']
def test_native_path_alternative_does_not_trigger_regrasp(monkeypatch):
    from pyrualean.scene_adaptation import SceneAdaptation
    from pyrualean.hosts import robodojo_tools as tools
    hand=SimpleNamespace(gripper=.3,tcp_pos=[-.3,-.1,.9],joints=[0.]*6)
    state=SimpleNamespace(truncated=False,arm=lambda arm:hand)
    target=SimpleNamespace(width=.03,top_z=.8)
    scene=SceneAdaptation.__new__(SceneAdaptation)
    scene.perception=SimpleNamespace(carried={'left':SimpleNamespace(target=target,hand=SimpleNamespace(pitch=90))})
    scene.robo=SimpleNamespace(OPEN=-1,state=lambda:state)
    scene.spare=lambda:300
    scene.next_operations={}
    scene.recovery=SimpleNamespace(operation_assistance=False)
    paths=[]
    def plan(*args, path='line'):
        paths.append(path)
        return None if path=='line' else ([0.]*6,10)
    scene.plan=plan
    monkeypatch.setattr(tools,'_target',lambda *args:(np.eye(4),None))
    assert scene.continue_transport(dict(arm='left',gripper=1,xyz=[-.25,-.25,.9],
                                         pitch=90,yaw=180,roll=0,path='line')) is None
    assert paths==['line','auto']


def test_contact_goal_respects_native_collision_and_measured_uncertainty(monkeypatch):
    from pyrualean.scene_adaptation import SceneAdaptation
    from pyrualean.hosts import robodojo_tools as tools
    hand = SimpleNamespace(joints=[0.]*6, gripper=1.)
    scene = SceneAdaptation.__new__(SceneAdaptation)
    scene.robo = SimpleNamespace(CLOSE=1, state=lambda: SimpleNamespace(arm=lambda arm: hand))
    scene.plan = lambda arm, q, legs, state, path: ([0.]*6, 1) if legs[0][2,3] >= .78 else None
    monkeypatch.setattr(tools, '_target', lambda arm,q,xyz,p,y,r: (pose(xyz,np.eye(3)), (p,y,r)))
    params = dict(arm='left', gripper=0, pitch=90,yaw=0,roll=0,path='line')
    nominal = np.array([-.38,-.14,.7796])
    measurement = dict(std_xyz_m=[.0003,.0004,.0017])
    result = scene.contact_goal(params, nominal, measurement)
    np.testing.assert_allclose(result, nominal+[0,0,.0017])
    np.testing.assert_allclose(measurement['command_offset_m'], [0,0,.0017])
    assert scene.contact_goal(params, np.array([-.38,-.14,.79]), measurement)[2] == .79
