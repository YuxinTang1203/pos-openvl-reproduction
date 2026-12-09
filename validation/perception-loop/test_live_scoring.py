import copy
import numpy as np

from score_live_correspondence import unique_matches, score_match
from pyrualean.openvl_geometry import calibrated_view


def test_initial_public_opening_is_usable_but_later_cached_state_is_not():
    from score_live_correspondence import attach_public_grippers
    truth={step:dict(joints={arm:[0.]*6 for arm in ('left','right')}) for step in (0,5)}
    public=dict(relation='cached_before_action_not_refreshed',environment_steps=0,
                value=dict(step=0,left=dict(joints=[0.]*6,gripper=1.),right=dict(joints=[0.]*6,gripper=.5)))
    assert attach_public_grippers(truth,public)
    assert truth[0]['grippers']=={'left':1.,'right':.5}
    public['environment_steps']=5
    assert not attach_public_grippers(truth,public)
    assert 'grippers' not in truth[5]
    public['relation']='returned_action_observation'
    public['value']['left']['joints'][0]=.2
    assert not attach_public_grippers(truth,public)
    assert 'grippers' not in truth[5]


def test_grasp_alias_does_not_double_count_and_previous_camera_uses_its_own_step():
    fit = dict(status='ok', source_rc=[20,30], target_rc=[40,50],
               cameras=['cam_left_wrist','previous:cam_left_wrist'])
    packet = dict(step=8, temporal_references={'source':[dict(camera='cam_left_wrist',step=3)]},
                  source={'constraints':[fit]},grasp={'constraints':[copy.deepcopy(fit)]})
    matches = list(unique_matches(packet))
    assert len(matches)==1
    assert matches[0][1]==[8,3]
    assert matches[0][2]==['cam_left_wrist','cam_left_wrist']


def test_multiple_keyframes_of_one_camera_have_distinct_capture_times():
    fit=dict(status='ok',source_rc=[20,30],target_rc=[40,50],
             cameras=['cam_left_wrist','previous:cam_left_wrist:2'])
    packet=dict(step=8,temporal_references={'source':[
        dict(camera='cam_left_wrist',step=5,frame_key='previous:cam_left_wrist'),
        dict(camera='cam_left_wrist',step=2,frame_key='previous:cam_left_wrist:2')]},source={'constraints':[fit]})
    matches=list(unique_matches(packet))
    assert matches[0][1]==[8,2]
    assert matches[0][2]==['cam_left_wrist','cam_left_wrist']


def test_metric_error_uses_same_material_point_in_each_object_pose(monkeypatch):
    import score_live_correspondence as module
    views=[]
    for x in (0.,.1):
        pose=np.eye(4);pose[:3,3]=[x,0,2]
        views.append(calibrated_view(dict(shape=[200,200],
            intrinsic_matrix=[[200,0,100],[0,200,100],[0,0,1]],extrinsic_matrix=pose.tolist())))
    point=np.array([0.,0.,1.])
    # A rigid material point moves 5 cm between the two observations.
    positions=[np.zeros(3),np.array([.05,0,0])]
    frames=[dict(orientations={'obj':[1,0,0,0]},positions={'obj':p.tolist()}) for p in positions]
    monkeypatch.setattr(module,'camera_at',lambda frame,camera:(views[int(camera)],np.zeros((200,200),bool)))
    monkeypatch.setattr(module,'hits',lambda *args:point[None])
    source=list(views[0].project(point)[:2]);target=list(views[1].project(point+positions[1])[:2])
    result=score_match(None,'obj',frames,['0','1'],dict(source_rc=source,target_rc=target,xyz_m=point.tolist()))
    assert result['eligible'] and result['error_px']==0 and result['error_mm']==0
    result=score_match(None,'obj',frames,['0','1'],dict(source_rc=source,target_rc=target,xyz_m=[0,0,1.01]))
    assert abs(result['error_mm']-10)<1e-8
