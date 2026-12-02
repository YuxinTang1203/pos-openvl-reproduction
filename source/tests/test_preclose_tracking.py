import numpy as np
from pyrualean.preclose_tracking import seed_current_target


def scene():
    rgb=np.random.default_rng(4).integers(0,255,(100,100,3),dtype=np.uint8)
    mask=np.zeros((100,100),bool);mask[20:80,20:80]=True
    return rgb,mask


def test_current_mask_seeds_avoid_robot_and_boundary():
    rgb,mask=scene();robot=np.zeros_like(mask);robot[20:40,20:80]=True
    seeds,report=seed_current_target(rgb,[mask],mask&~robot,robot)
    assert report['reason']=='current_visible_target_seeded'
    xy=seeds[:,0].astype(int)
    assert not robot[xy[:,1],xy[:,0]].any()
    assert (xy[:,1]>=42).all() and (xy[:,0]>=22).all()


def test_old_prior_is_not_substituted_when_current_detector_fails():
    rgb,mask=scene()
    seeds,r=seed_current_target(rgb,[],mask,np.zeros_like(mask))
    assert seeds is None and r['reason']=='current_target_not_uniquely_associated'


def test_same_prior_cannot_choose_between_distinct_current_instances():
    rgb,mask=scene();a=mask.copy();b=mask.copy();a[:,50:]=False;b[:,:50]=False
    seeds,r=seed_current_target(rgb,[a,b],mask,np.zeros_like(mask))
    assert seeds is None and r['association']=='ambiguous'


def test_textureless_target_does_not_invent_measurements():
    rgb,mask=scene();rgb[:]=100
    seeds,r=seed_current_target(rgb,[mask],mask,np.zeros_like(mask))
    assert seeds is None and r['reason']=='insufficient_visible_preclose_points'


def test_image_robot_evidence_preserves_an_open_finger_gap():
    from pyrualean.preclose_tracking import refine_robot_occlusion
    geometric=np.zeros((40,40),bool);geometric[5:35,5:35]=True
    fingers=np.zeros_like(geometric);fingers[5:35,5:12]=True;fingers[5:35,28:35]=True
    robot,source=refine_robot_occlusion(geometric,[fingers])
    assert source=='current_robot_segmentation'
    assert not robot[20,20] and robot[20,8]


def test_missing_or_unrelated_robot_segmentation_cannot_invent_clear_space():
    from pyrualean.preclose_tracking import refine_robot_occlusion
    geometric=np.zeros((40,40),bool);geometric[5:25,5:25]=True
    elsewhere=np.zeros_like(geometric);elsewhere[30:,30:]=True
    for masks in ([],[elsewhere]):
        robot,source=refine_robot_occlusion(geometric,masks)
        assert source=='geometric_fallback' and np.array_equal(robot,geometric)


def test_large_robot_overlap_does_not_erase_remaining_visible_material():
    rgb,mask=scene();robot=np.zeros_like(mask);robot[20:60,20:80]=True
    seeds,r=seed_current_target(rgb,[mask],mask&~robot,robot)
    assert seeds is not None and r['association']=='matched'
    assert not robot[seeds[:,0,1].astype(int),seeds[:,0,0].astype(int)].any()
