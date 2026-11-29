import numpy as np
import pytest
from pyrualean.hosts.robodojo_sight import View
from pyrualean.relation_perception import free_geometry,support_relation,support_transition


def cube_views(z):
    observations=[]
    for x in (-.5,.5):
        pose=np.eye(4);pose[:3,3]=[x,0,.5]
        back=pose[:3,3]-[0,0,.2];back/=np.linalg.norm(back)
        right=np.cross([0,0,1],back);right/=np.linalg.norm(right)
        pose[:3,:3]=np.column_stack((right,np.cross(back,right),back))
        view=View([[240,0,160],[0,240,120],[0,0,1]],pose,(240,320))
        rr,cc=np.indices(view.shape);rays=view.rays(rr,cc)
        low=np.array([-.04,-.04,z-.04]);high=np.array([.04,.04,z+.04])
        with np.errstate(divide='ignore',invalid='ignore'):
            t0=(low-view.pos)/rays;t1=(high-view.pos)/rays
        near=np.minimum(t0,t1).max(axis=-1);far=np.maximum(t0,t1).min(axis=-1)
        mask=(far>=near)&(far>0)
        observations.append((view,mask,np.zeros_like(mask)))
    return observations


def test_free_height_tracks_translation_without_table_or_cached_height():
    for z in (.1,.35):
        g=free_geometry(cube_views(z), radius_m=.25, spacing_m=.003)
        assert g['status']=='measured',g
        assert abs(g['center_xyz_m'][2]-z)<.015
    single=free_geometry(cube_views(.35)[:1])
    assert single['status']=='unknown' and single['bounds_m'] is None


def geom(low,high):
    return {'status':'measured','bounds_m':[low,high],
            'center_xyz_m':((np.array(low)+high)/2).tolist(),'boundary_error_m':.001}


def pair(x=0,z=.04):
    a=geom([x-.02,-.02,z-.02],[x+.02,.02,z+.02])
    b=geom([-.04,-.04,-.02],[.04,.04,.02])
    return {'target':a,'reference':b,'relation':support_relation(a,b)}


def test_contact_separation_and_suspension_are_distinct():
    assert pair()['relation']['status']=='contact_compatible'
    assert pair(x=.1)['relation']['status']=='separated'
    assert pair(z=.09)['relation']['status']=='above_with_gap'
    assert pair()['relation']['physical_support_confirmed'] is False


@pytest.mark.parametrize('released,withdrawn,identity,time',[(False,True,True,1),(True,False,True,1),(True,True,False,1),(True,True,True,0)])
def test_contact_image_alone_does_not_claim_support(released,withdrawn,identity,time):
    result=support_transition(pair(),pair(),released=released,withdrawn=withdrawn,same_instances=identity,elapsed_s=time)
    assert not result['success']


def test_temporal_loss_is_not_fabricated_from_one_separated_image():
    kwargs=dict(released=True,withdrawn=True,same_instances=True,elapsed_s=1)
    assert support_transition(pair(),pair(),**kwargs)['status']=='supported'
    assert support_transition(pair(),pair(x=.1),**kwargs)['status']=='support_relation_lost'
    assert support_transition(pair(x=.1),pair(x=.1),**kwargs)['status']=='separated'
    assert support_transition(pair(),pair(z=.09),**kwargs)['success'] is False
    shifted=pair(x=.005)
    assert support_transition(pair(),shifted,**kwargs)['status']=='unknown'


def test_bad_or_incomplete_geometry_cannot_pass():
    g=geom([-.02,-.02,.02],[.02,.02,.06]);g['boundary_error_m']=.02
    assert support_relation(g,pair()['reference'])['status']=='unknown'
    assert support_relation({'status':'unknown'},pair()['reference'])['status']=='unknown'


def test_shape_prior_moves_in_world_without_reusing_original_world_height():
    from itertools import product
    from pyrualean.shape_pose import fit_shape_pose
    vertices=np.array(list(product([-.04,.04],repeat=3)))
    for z in (.1,.35):
        estimate=fit_shape_pose(cube_views(z),vertices)
        assert estimate['status']=='measured',estimate
        assert abs(estimate['center_xyz_m'][2]-z)<.005
        assert estimate['execution_ready'] is False
    frame=pair()
    frame['target']['uncertainty_calibrated']=False
    result=support_transition(frame,frame,released=True,withdrawn=True,
                              same_instances=True,elapsed_s=1)
    assert not result['success']


def test_partial_camera_does_not_veto_visible_camera_and_prior_is_not_evidence():
    from itertools import product
    from pyrualean.shape_pose import fit_shape_pose
    observations=cube_views(.1)
    view,mask,_=observations[0]
    rows=np.nonzero(mask)[0]
    hidden=np.indices(mask.shape)[0]>np.quantile(rows,.2)
    observations[0]=(view,mask & ~hidden,hidden)
    vertices=np.array(list(product([-.04,.04],repeat=3)))
    fit=fit_shape_pose(observations,vertices,initial_pose=[0,0,.1,0,0,0])
    assert fit['status']=='measured',fit
    assert abs(fit['center_xyz_m'][2]-.1)<.006
    assert min(q['visible_fraction'] for q in fit['view_fit'])<.3
    missing=[(v,np.zeros_like(m),h) for v,m,h in observations]
    assert fit_shape_pose(missing,vertices,initial_pose=[0,0,.1,0,0,0])['status']=='unknown'


def test_convex_gap_rejects_overlap_of_only_axis_aligned_boxes():
    from itertools import product
    from scipy.spatial.transform import Rotation
    from pyrualean.relation_perception import convex_contact_gap
    cube=np.array(list(product([-.05,.05],repeat=3)))
    rotated=cube@Rotation.from_euler('z',45,degrees=True).as_matrix().T
    other=rotated+[.1,.1,0]
    assert np.all(np.minimum(rotated.max(0),other.max(0))-np.maximum(rotated.min(0),other.min(0))>0)
    assert convex_contact_gap(rotated,other)>.03
    assert abs(convex_contact_gap(cube,cube+[0,0,.1]))<1e-9


def test_fixed_camera_stability_ignores_distant_arm_motion_but_not_target_motion():
    import cv2
    from pyrualean.relation_perception import fixed_camera_stability
    rng=np.random.default_rng(4)
    a=np.zeros((200,240,3),np.uint8);a[80:100,100:120]=rng.integers(30,240,(20,20,3),dtype=np.uint8)
    mask=np.zeros(a.shape[:2],bool);mask[80:100,100:120]=True
    b=a.copy();b[30:60,70:180]=255
    assert fixed_camera_stability(a,b,mask,.002)['stable']
    moved=cv2.warpAffine(a,np.float32([[1,0,6],[0,1,0]]),(240,200))
    assert not fixed_camera_stability(a,moved,mask,.002)['stable']
    assert not fixed_camera_stability(a,a,mask,None)['stable']
