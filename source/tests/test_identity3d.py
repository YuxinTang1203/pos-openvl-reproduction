import numpy as np
from pyrualean.identity3d import motion_votes, verdict
from pyrualean.mast3r_auto_v36 import meta
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.hosts.robodojo_sight import head_view


def test_calibrated_votes_distinguish_same_target_motion_from_stationary():
    metadata=meta(head_view());view=calibrated_view(metadata)
    xyz=np.array([[x,y,.8] for x in [-.2,-.19,-.18] for y in [-.1,-.09,-.08]])
    motion=np.eye(4);motion[2,3]=.08
    r,c,_=view.project(xyz+motion[:3,3])
    carry,static=motion_votes(xyz,np.c_[r,c],metadata,motion)
    assert carry.all() and not static.any()
    r,c,_=view.project(xyz)
    carry,static=motion_votes(xyz,np.c_[r,c],metadata,motion)
    assert static.all() and not carry.any()


def test_no_motion_is_not_identity_confirmation():
    metadata=meta(head_view());view=calibrated_view(metadata);xyz=np.array([[-.2,-.1,.8]])
    r,c,_=view.project(xyz)
    carry,static=motion_votes(xyz,np.c_[r,c],metadata,np.eye(4))
    assert not carry.any() and not static.any()


def test_multiview_evidence_does_not_override_empty_or_contradictory_evidence():
    good=dict(carry=12,matched=14,static=0,carry_span_px=25.)
    assert verdict([good,good],True)=='confirmed'
    assert verdict([good,good],False)=='unknown'
    assert verdict([good],True)=='unknown'
    conflict=dict(carry=0,matched=10,static=8,carry_span_px=0.)
    assert verdict([good,good,conflict],True)=='unknown'
