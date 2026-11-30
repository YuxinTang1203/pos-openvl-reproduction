from types import SimpleNamespace
import numpy as np
import pytest
from pyrualean.perception_belief import EvidenceLedger, PerceptionBelief, validate_config

def test_deduplication_bounds_and_copy():
    ledger = EvidenceLedger(2)
    data = {'point': np.ones(3)}
    assert ledger.add('a', 1, 'features', 'rgb', data)
    assert not ledger.add('a', 1, 'features', 'rgb', data)
    data['point'][0] = 99
    assert ledger.recent('a')[0]['payload']['point'][0] == 1
    ledger.add('b', 2, 'features', 'rgb', {})
    ledger.add('c', 3, 'features', 'rgb', {})
    assert not ledger.recent('a') and len(ledger.keys) == 2

def test_binding_specific_cache():
    belief = PerceptionBelief({})
    a = SimpleNamespace(reference='a', binding={'id': 1}, description={'part':'rim'})
    b = SimpleNamespace(reference='a', binding={'id': 2}, description={'part':'rim'})
    assert belief.key(a, 3) != belief.key(b, 3)
    assert not belief.enabled('geometry')
    for options in ({'stage':'bad'}, {'max_records':True}, {'max_age_steps':0}):
        with pytest.raises(ValueError):
            validate_config(options)

def test_identity_conflict_expiry_and_repeat():
    from pyrualean.perception_belief import IdentityWindow
    w=IdentityWindow(4)
    assert w.update(1,{'status':'confirmed'})['status']=='confirmed'
    assert w.update(1,{'status':'confirmed'})['independent_observations']==1
    assert w.update(2,{'status':'stationary'},'other')['conflict']
    assert w.update(3,{'status':'confirmed','support_co_motion':True})['status']=='unknown'
    assert w.verdict(10)['status']=='unknown'

def test_surface_registration_rotation_outliers_and_degenerate():
    from pyrualean.surface_geometry import register, rigid_fit
    rng=np.random.default_rng(8)
    a=rng.normal(0,.03,(24,3))
    angle=.3
    r=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    t=np.array([.02,-.01,.08]);b=a@r.T+t
    desc=rng.uniform(0,255,(24,128)).astype(np.float32)
    ref=dict(status='measured',points=a,descriptors=desc,sigma_m=.002)
    result=register(ref,{**ref,'points':b})
    assert result['status']=='measured' and result['motion']=='rigid'
    np.testing.assert_allclose(result['rotation'],r,atol=1e-6)
    np.testing.assert_allclose(result['translation'],t,atol=1e-6)
    result=register(ref,{**ref,'points':a+t})
    assert result['motion']=='translation'
    bad=b.copy();bad[:12]+=.2
    assert register(ref,{**ref,'points':bad})['status']=='unknown'
    with pytest.raises(ValueError):
        rigid_fit(np.zeros((6,3)),np.zeros((6,3)))

def test_temporal_filter_keeps_prediction_without_inventing_observation():
    from pyrualean.perception_belief import FeatureTrack
    f=FeatureTrack()
    assert f.observe([0,0,.8],.002,1)=='observed'
    covariance=f.covariance.copy()
    assert f.observe([0,0,.8],.002,1)=='duplicate'
    np.testing.assert_allclose(f.covariance,covariance)
    assert f.receipt(3)['status']=='predicted' and f.observed_step==1
    assert f.observe([.1,0,.8],.002,4)=='conflict'
    assert f.observe([.101,0,.8],.002,5)=='observed'
    assert f.xyz[0]>.09
    with pytest.raises(ValueError): f.observe([0,0,0],.002,2)

def test_relative_correction_leaves_axial_transit_to_planner():
    from pyrualean.perception_belief import bounded_correction
    result=bounded_correction([0,0,0],[.02,0,-.03],{'sigma_m':.001},{'sigma_m':.001},[0,0,1])
    assert result['status']=='correct' and 0<result['xyz_m'][0]<=.01
    assert result['xyz_m'][2]==0
    assert bounded_correction([0,0,0],[.001,0,0],{}, {},[0,0,1])['status']=='observe'

class View:
    shape=(480,640)
    fx=400.
    pos=np.array([0.,0.,1.])
    def project(self,p):
        p=np.asarray(p)
        depth=1.-p[...,2]
        return 240.+400*p[...,1]/depth,320.+400*p[...,0]/depth,depth

def test_decision_view_rejects_bad_and_unproductive_repeat():
    from pyrualean.perception_belief import decision_view_score
    view=View()
    points=np.array([[-.02,0,.5],[.02,0,.5]])
    score=decision_view_score(view,points,{},[0,0,1],identity=True)
    assert score>0
    assert decision_view_score(view,points,{},[0,0,1],identity=True,
                               failed_rays=[np.array([0,0,1.])]) is None
    assert decision_view_score(view,[[0,0,2]],{},[0,0,1]) is None

def test_relation_sequence_requires_order_evidence_and_can_recover():
    from pyrualean.perception_belief import RelationSequence
    m=RelationSequence(('released','withdrawn','stable'))
    assert not m.observe('stable',1,supported=True,source='rgb')
    assert not m.observe('released',1,supported=True,source='command')
    assert m.observe('released',2,supported=True,source='public_opening')
    assert not m.observe('withdrawn',1,supported=True,source='public_tcp')
    assert m.observe('withdrawn',3,supported=True,source='public_tcp')
    assert not m.observe('stable',4,supported=False,source='rgb')
    assert m.observe('stable',5,supported=True,source='rgb')
    assert m.complete
    m.observe('stable',6,supported=False,source='rgb',contradiction=True)
    assert not m.complete and m.revoked
    assert m.observe('stable',7,supported=True,source='fresh_rgb') and m.complete

def test_progress_requires_actual_object_lift_and_current_support():
    from pyrualean.perception_belief import relation_monitor,update_relations
    b=PerceptionBelief({'stage':'relations'})
    s=SimpleNamespace(reference='a',description={'terminal_regrasp_lift_m':.05},
                      released_step=None,measurements={},measured_step=-1)
    m=relation_monitor(b,s)
    for i,name in enumerate(('opened','withdrawn','stable_support','closed')):
        m.observe(name,i,supported=True,source='rgb')
    hand=SimpleNamespace(gripper=.3,tcp_pos=np.array([0,0,2.]))
    # Even a huge TCP lift plus identity cannot establish the metric object lift.
    assert not update_relations(b,s,5,hand,observed={'status':'confirmed'})['complete']
    mem=b.instances['a']
    mem['regrasp_object_origin']=np.array([0,0,.8])
    mem['object_observation']=(6,{'motion':{'status':'measured','current_center':[0,0,.86],'sigma_m':.002}})
    mem['support_observation']=(6,{'status':'moving'})
    assert not update_relations(b,s,6,hand,observed={'status':'confirmed'})['complete']
    mem['object_observation']=(7,{'motion':{'status':'measured','current_center':[0,0,.86],'sigma_m':.002}})
    mem['support_observation']=(7,{'status':'static'})
    assert update_relations(b,s,7,hand,observed={'status':'confirmed'})['complete']

def test_world_and_hand_feature_frames_do_not_share_a_filter():
    from pyrualean.perception_belief import filter_features
    b=PerceptionBelief({'stage':'servo'})
    s=SimpleNamespace(reference='a',holder=None)
    measured={'source':{'status':'ok','xyz_m':[0,0,.8],'sigma_m':.002}}
    out=filter_features(b,s,1,measured)
    assert out['source']['temporal']['status']=='observed'
    assert measured['source']['xyz_m']==[0,0,.8] and 'temporal' not in measured['source']

def test_shadow_refresh_is_read_only_and_rebinds_at_same_instant():
    from pyrualean.interaction_loop import InteractionLoop
    from pyrualean.interaction_state import InteractionState
    loop=InteractionLoop.__new__(InteractionLoop)
    loop.current=InteractionState('a','lift',{}, {'id':1}, None)
    loop.belief=PerceptionBelief({'stage':'shadow'})
    calls=[]
    def measure(state):
        calls.append(state.binding['id'])
        return {'status':'observed','step':4,'source':{'status':'unknown'}}
    loop.observer=SimpleNamespace(primitives=SimpleNamespace(
        env=SimpleNamespace(get_status=lambda:{'step':4})),measure=measure)
    loop.measurement_cache={}
    loop.publish=lambda *args,**kwargs:None
    assert loop.refresh()['step']==4
    loop.refresh()
    assert calls==[1]
    loop.current.binding={'id':2}
    loop.refresh()
    assert calls==[1,2]

def test_release_prediction_retains_observation_age():
    from pyrualean.perception_belief import FeatureTrack,advance_features
    b=PerceptionBelief({'stage':'servo'})
    track=FeatureTrack();track.observe([.01,0,0],.002,1)
    b.instances['a']={'tracks':{'source':{'frame':('hand','left'),'track':track}}}
    s=SimpleNamespace(reference='a',holder=None,stability='unknown')
    hand=SimpleNamespace(eef_quat=[1,0,0,0],tcp_pos=np.array([.1,.2,.8]))
    advance_features(b,s,3,hand)
    np.testing.assert_allclose(track.xyz,[.11,.2,.8])
    assert track.observed_step==1 and track.receipt(3)['status']=='predicted'

def test_tilted_surface_from_rendered_rgb_is_not_flattened():
    import cv2
    from pyrualean.hosts.robodojo_sight import View as CalibratedView
    from pyrualean.surface_geometry import reconstruct
    rng=np.random.default_rng(19)
    texture=cv2.GaussianBlur(rng.integers(0,256,(400,400),dtype=np.uint8),(3,3),0)
    center=np.array([0.,0.,.8])
    normal=np.array([.25,0.,1.]);normal/=np.linalg.norm(normal)
    ex=np.cross([0.,1.,0.],normal);ex/=np.linalg.norm(ex)
    ey=np.cross(normal,ex)
    samples=[]
    for offset in ([.02,-.10,.22],[.10,-.10,.22],[-.06,-.10,.22]):
        position=center+offset
        back=np.array(offset)/np.linalg.norm(offset)
        right=np.cross([0.,0.,1.],back);right/=np.linalg.norm(right)
        matrix=np.eye(4);matrix[:3,:3]=np.column_stack((right,np.cross(back,right),back))
        matrix[:3,3]=position
        view=CalibratedView([[500.,0.,240.],[0.,500.,240.],[0.,0.,1.]],matrix,(480,480))
        rr,cc=np.indices(view.shape)
        rays=view.rays(rr,cc)
        depth=np.dot(center-position,normal)/(rays@normal)
        points=position+rays*depth[...,None]
        u=(points-center)@ex;v=(points-center)@ey
        rgb=cv2.remap(texture,(u/.0004+200).astype(np.float32),
                      (v/.0004+200).astype(np.float32),cv2.INTER_LINEAR)
        mask=(np.abs(u)<.065)&(np.abs(v)<.065)&(depth>0)
        rgb[~mask]=0
        samples.append((view,mask,np.repeat(rgb[...,None],3,axis=-1)))
    surface=reconstruct(samples)
    assert surface['status']=='measured'
    assert abs(np.dot(surface['normal'],normal))>.99
    assert np.ptp(surface['points'][:,2])>.01
    assert np.median(np.abs((surface['points']-center)@normal))<.003
    assert reconstruct(samples,min_world_z=.9)['status']=='unknown'
    from pyrualean.patch_stereo import corroborate
    r0,c0,_=samples[0][0].project(center)
    r1,c1,_=samples[1][0].project(center)
    assert corroborate(samples[0],samples[1],[r0,c0],[r1,c1],center,normal)[0]
    blank=(samples[1][0],samples[1][1],np.zeros_like(samples[1][2]))
    assert not corroborate(samples[0],blank,[r0,c0],[r1,c1],center,normal)[0]

    from pyrualean.support_motion import SupportMotion
    names=('head','left','right')
    tracker=SupportMotion(surface['points'],samples,names,anchors_rc=surface['anchors_rc'])
    reading=tracker.observe({name:(sample[0],sample[2]) for name,sample in zip(names,samples)})
    assert reading['status']=='static' and reading['motion']['status']=='measured'
    np.testing.assert_allclose(reading['motion']['translation'],[0,0,0],atol=.003)
    hidden=tracker.observe({name:(sample[0],np.zeros_like(sample[2])) for name,sample in zip(names,samples)})
    assert hidden['status']=='unknown' and hidden['motion']['status']=='unknown'


def test_completed_local_relation_interrupts_actions_without_finishing_episode():
    from pyrualean.interaction_loop import InteractionLoop,InteractionPending
    from pyrualean.interaction_state import InteractionState
    loop=InteractionLoop.__new__(InteractionLoop)
    loop.busy=False
    loop.current=InteractionState('a','lift',{'relation':'lift'}, {}, None)
    loop.belief=PerceptionBelief({'stage':'relations'})
    hand=SimpleNamespace(gripper=.3,tcp_pos=np.array([0,0,.85]),eef_quat=[1,0,0,0])
    loop.robo=SimpleNamespace(CLOSE=1,OPEN=-1,KEEP=0,state=lambda:SimpleNamespace(arm=lambda _:hand))
    loop.observer=SimpleNamespace(primitives=SimpleNamespace(env=SimpleNamespace(get_status=lambda:{'step':10})))
    loop.recovery=SimpleNamespace(perception=SimpleNamespace(closed={},carried={}))
    loop.scene=SimpleNamespace(released={})
    loop.new_close_arm='left'
    loop.publish=lambda *args,**kwargs:None
    finished=[]
    loop.kit=SimpleNamespace(_finish=lambda args:finished.append(args))
    result=SimpleNamespace(steps_used=1,holding=True)
    with pytest.raises(InteractionPending,match='local_relation_confirmed'):
        loop.after('set_gripper',{'arm':'left','gripper':1},result,{'status':'confirmed'})
    assert not finished and loop.belief.receipt(loop.current)['progress']['complete']
    with pytest.raises(InteractionPending,match='local_relation_confirmed'):
        loop.before('move_to',{'arm':'left','gripper':0})
    assert loop.acknowledge_interaction()['acknowledged']

def test_optional_learned_correspondences_require_explicit_masks_and_budget():
    import cv2
    from pyrualean.hosts.robodojo_sight import View as Camera
    from pyrualean.surface_geometry import reconstruct
    center=np.array([0.,0.,.8])
    points=np.array([[x,y,.8] for x in (-.03,0,.03) for y in (-.03,0,.03)])
    samples=[]
    pixels=[]
    for offset in ([-.12,-.2,.3],[.12,-.2,.3]):
        back=np.array(offset)/np.linalg.norm(offset)
        right=np.cross([0.,0.,1.],back);right/=np.linalg.norm(right)
        pose=np.eye(4);pose[:3,:3]=np.column_stack((right,np.cross(back,right),back));pose[:3,3]=center+offset
        view=Camera([[400.,0,240],[0,400.,240],[0,0,1]],pose,(480,480))
        r,c,_=view.project(points);pixels.append(np.c_[r,c])
        mask=np.zeros((480,480),np.uint8)
        cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(np.c_[c,r]).astype(np.int32)),1)
        mask=cv2.dilate(mask,np.ones((9,9),np.uint8)).astype(bool)
        samples.append((view,mask,np.full((480,480,3),100,np.uint8)))
    class Matcher:
        calls=0;max_calls=2
        def match(self,a,b):
            self.calls+=1
            return {'rc_a':pixels[0],'rc_b':pixels[1]}
    matcher=Matcher()
    measured=reconstruct(samples,matcher=matcher)
    # A perfect geometric proposal on uniform RGB lacks material evidence.
    assert measured['status']=='unknown'
    assert matcher.calls==1
    matcher.calls=2
    assert reconstruct(samples,matcher=matcher)['status']=='unknown'
    # Unsegmented wrist context is insufficient to claim an associated surface.
    whole=[samples[0],(samples[1][0],np.ones((480,480),bool),samples[1][2])]
    matcher.calls=0
    assert reconstruct(whole,matcher=matcher)['status']=='unknown' and matcher.calls==0
    class Broken(Matcher):
        def match(self,a,b):raise RuntimeError('GPU unavailable')
    assert reconstruct(samples,matcher=Broken())['status']=='unknown'

def test_execution_frames_reach_observer_without_changing_original_trace():
    from pyrualean.interaction_perception import InteractionPerception
    p=InteractionPerception.__new__(InteractionPerception)
    seen=[]
    p.primitives=SimpleNamespace(contact_frame=None,perception_frame_observer=lambda obs:seen.append(obs))
    obs={'state':{},'vision':{'cam_left_wrist':{'color':np.zeros((10,10,3),np.uint8)}}}
    def move():
        p.primitives.contact_frame(obs)
        p.primitives.contact_frame(obs)
        return 42
    result,frames=p.capture_move('left',move,(),{})
    assert result==42 and len(frames)==2 and len(seen)==2
    assert p.primitives.contact_frame is None
    def failed(obs):raise ValueError('bad optional frame')
    p.primitives.perception_frame_observer=failed
    result,frames=p.capture_move('left',move,(),{})
    assert result==42 and len(frames)==2 and 'ValueError' in p.primitives.perception_frame_error

def test_required_lift_uses_object_motion_not_just_a_short_verified_grasp():
    from pyrualean.perception_belief import relation_monitor,update_relations
    b=PerceptionBelief({'stage':'relations'})
    s=SimpleNamespace(reference='a',description={'relation':'lift','minimum_lift_m':.1},
                      released_step=None,measurements={},measured_step=-1)
    monitor=relation_monitor(b,s)
    monitor.observe('closed',1,supported=True,source='public_opening')
    hand=SimpleNamespace(gripper=.3,tcp_pos=np.array([0,0,2.]))
    memory=b.instances['a']
    memory['object_observation']=(2,{'motion':{'status':'measured','original_center':[0,0,.8],
                                            'current_center':[0,0,.84],'sigma_m':.002}})
    assert not update_relations(b,s,2,hand,observed={'status':'confirmed'})['complete']
    memory['object_observation']=(3,{'motion':{'status':'measured','original_center':[0,0,.8],
                                            'current_center':[0,0,.91],'sigma_m':.002}})
    assert update_relations(b,s,3,hand,observed={'status':'confirmed'})['complete']
