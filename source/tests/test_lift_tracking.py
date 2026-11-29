from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean import lift_tracking as tracking
from pyrualean import sam3_grasp as grasp
from pyrualean.hosts import robodojo_sight as sight


@pytest.mark.parametrize('stationary,expected', [(False,'confirmed'),(True,'stationary')])
def test_closure_settling_preserves_tracks_but_starts_rigid_reference_after_contact(monkeypatch,stationary,expected):
    seeds=np.array([[[x,y]] for x in (20,30,40) for y in (20,30,40)],np.float32)
    poses=[];views=[];images=[]
    for i,z in enumerate((0.,0.,.02,.04,.06)):
        pose=np.eye(4);pose[2,3]=z;poses.append(pose)
        camera=pose.copy();camera[2,3]+=.95
        views.append(sight.View([[300,0,100],[0,300,100],[0,0,1]],camera,(200,200)))
        images.append(np.full((200,200),i,np.uint8))
    settled=seeds+np.array([10,0],np.float32)
    xy,_=views[1].on_plane(settled[:,0,1],settled[:,0,0],.8);world=np.c_[xy,np.full(len(xy),.8)]
    actual=[seeds,settled]
    for v in views[2:]:
        r,c,_=v.project(world)
        actual.append(np.c_[c,r].astype(np.float32)[:,None] if stationary else settled)
    def flow(a,b,p,*args,**kwargs):
        return actual[int(b[0,0])].copy(),np.ones((len(seeds),1),np.uint8),np.zeros((len(seeds),1),np.float32)
    monkeypatch.setattr(tracking.cv2,'calcOpticalFlowPyrLK',flow)
    result=tracking.point_motion(views,images,poses,seeds,.8,motion_start=1)
    assert result['status']==expected and result['surviving_points']==len(seeds)
    if not stationary:
        assert tracking.point_motion(views,images,poses,seeds,.8)['status']=='unknown'


def test_transfer_requires_original_camera_identity_and_preserves_whole_instance(monkeypatch):
    shape=(100,100);robot=np.zeros(shape,bool);whole=robot.copy();whole[20:80,20:80]=1
    part=robot.copy();part[35:65,35:65]=1
    view=SimpleNamespace(shape=shape,project=lambda _: (50.,50.,.2))
    target=SimpleNamespace(camera='cam_head',query='selected',surface=None,center=[0,0,0])
    monkeypatch.setattr(grasp,'observe',lambda *a:(view,[whole],robot))
    monkeypatch.setattr(grasp,'expected_region',lambda *a:whole)
    mask,log=tracking.bound_seed_mask(None,target,{},'cam_left_wrist',view,robot,[part,whole])
    assert np.array_equal(mask,whole) and log['source_overlap']==1.
    wrong=robot.copy();wrong[:10,:10]=1
    monkeypatch.setattr(grasp,'expected_region',lambda *a:wrong)
    mask,log=tracking.bound_seed_mask(None,target,{},'cam_left_wrist',view,robot,[whole])
    assert mask is None and log['reason']=='source_identity_unavailable'


def test_transfer_abstains_on_distinct_overlapping_instance_proposals(monkeypatch):
    shape=(100,100);robot=np.zeros(shape,bool);a=robot.copy();b=robot.copy()
    a[20:70,20:60]=1;b[40:90,40:80]=1
    view=SimpleNamespace(shape=shape,project=lambda _: (50.,50.,.2))
    target=SimpleNamespace(camera='cam_head',query='selected',surface=None,center=[0,0,0])
    monkeypatch.setattr(grasp,'observe',lambda *args:(view,[a],robot))
    monkeypatch.setattr(grasp,'expected_region',lambda *args:a)
    mask,log=tracking.bound_seed_mask(None,target,{},'cam_left_wrist',view,robot,[a,b])
    assert mask is None and log['reason']=='ambiguous_anchor_candidates'


@pytest.mark.parametrize("rest_rgb,carry_rgb,expected", [
    ((104, 42, 135), (184, 160, 123), "confirmed"),
    ((184, 160, 123), (184, 160, 123), "unknown"),
    ((184, 160, 123), (104, 42, 135), "unknown"),
])
def test_motion_with_two_candidates_checks_identity_at_both_heights(monkeypatch, rest_rgb, carry_rgb, expected):
    height = width = 200
    transform = np.eye(4)
    transform[2, 3] = 1.25
    view = sight.View([[300, 0, 100], [0, 300, 100], [0, 0, 1]], transform, (height, width))
    xy = np.array([[x, y] for x in np.linspace(-.018, .018, 15) for y in np.linspace(-.018, .018, 15)])
    surface = np.column_stack((xy, np.full(len(xy), .8)))
    rest = grasp.projected_mask(view, surface)
    observations, poses = [], []
    for dx, dz in ((0., 0.), (.06, .025), (.09, .055)):
        pose = np.eye(4)
        pose[:3, 3] = [dx, 0., dz]
        carried = grasp.projected_mask(view, surface + pose[:3, 3])
        color = np.zeros((height, width, 3), dtype=np.uint8)
        color[rest] = rest_rgb
        color[carried] = carry_rgb if dz else (184, 160, 123)
        observations.append({"vision": {"cam_left_wrist": {"color": color}}, "masks": [rest, carried]})
        poses.append(pose)
    monkeypatch.setattr(grasp, "observe", lambda p, o, c, q: (view, o["masks"], np.zeros_like(rest)))
    result = tracking.appearance_motion(None, SimpleNamespace(query="selected"), observations,
                                        "cam_left_wrist", rest, surface, poses)
    assert result["status"] == expected
    assert len(result["checkpoints"]) == 2


@pytest.mark.parametrize("same,holding,expected", [
    (False, True, "confirmed"),
    (True, True, "unknown"),
    (False, False, "unknown"),
])
def test_wrist_reobservation_keeps_appearance_and_holding_requirements(monkeypatch, same, holding, expected):
    transform = np.eye(4)
    transform[2, 3] = 1.25
    view = sight.View([[300, 0, 100], [0, 300, 100], [0, 0, 1]], transform, (200, 200))
    surface = np.array([[x, y, .8] for x in np.linspace(-.018, .018, 15) for y in np.linspace(-.018, .018, 15)])
    moved = surface + [.09, 0., .055]
    rest, carry = (grasp.projected_mask(view, points) for points in (surface, moved))
    target_rgb = [184, 160, 123]
    pixels = np.zeros((200, 200, 3), dtype=np.uint8)
    pixels[rest] = target_rgb if same else [104, 42, 135]
    pixels[carry] = target_rgb
    obs = {"vision": {"cam_left_wrist": {"color": pixels}}}
    source = grasp.mask_chroma(obs, "cam_left_wrist", carry)
    monkeypatch.setattr(grasp, "observe", lambda *args: (view, [rest, carry], np.zeros_like(rest)))
    target = SimpleNamespace(query="selected")
    reading = grasp.compare_lift_view(None, target, obs, "cam_left_wrist", surface,
                                      moved, holding, source_chroma=source)
    assert reading["competing_instances"]
    assert reading["status"] == expected


def test_active_wrist_motion_distinguishes_carried_points_from_fixed_points(monkeypatch):
    transform = np.eye(4)
    transform[2, 3] = 1.25
    intrinsics = [[300, 0, 100], [0, 300, 100], [0, 0, 1]]
    first = sight.View(intrinsics, transform, (200, 200))
    moved = transform.copy()
    moved[0, 3] = .036
    second = sight.View(intrinsics, moved, (200, 200))
    xy = np.array([[x, y] for x in (70, 85, 100, 115) for y in (75, 90, 105)])
    rows, valid = first.on_plane(xy[:, 1], xy[:, 0], .8)
    assert valid.all()
    anchor = {"pixels_xy": xy, "rest_xyz": np.column_stack((rows, np.full(len(xy), .8)))}
    gray = np.random.default_rng(0).integers(20, 240, (200, 200), dtype=np.uint8)

    def frame(pixels, view):
        return {"state": {"view": view}, "vision": {"cam_left_wrist": {
            "color": np.repeat(pixels[..., None], 3, axis=2)}}}

    monkeypatch.setattr(tracking.tools, "_view", lambda camera, state: state["view"])
    before = frame(gray, first)
    assert tracking.verify_after_wrist_shift(before, frame(gray, second),
                                            "cam_left_wrist", anchor)["status"] == "confirmed"
    assert tracking.verify_after_wrist_shift(before, frame(np.roll(gray, -24, axis=1), second),
                                            "cam_left_wrist", anchor)["status"] == "unknown"


@pytest.mark.parametrize('rest_rgb,carry_rgb,holding,expected', [
    ([104,42,135], [184,160,123], True, 'confirmed'),
    ([184,160,123], [104,42,135], True, 'unknown'),
    ([184,160,123], [184,160,123], True, 'unknown'),
    ([104,42,135], [184,160,123], False, 'unknown'),
])
def test_passive_ambiguity_reuses_bound_appearance_without_lowering_thresholds(monkeypatch, rest_rgb, carry_rgb, holding, expected):
    transform = np.eye(4); transform[2,3] = 1.25
    view = sight.View([[300,0,100],[0,300,100],[0,0,1]], transform, (200,200))
    surface = np.array([[x,y,.8] for x in np.linspace(-.018,.018,15) for y in np.linspace(-.018,.018,15)])
    delta = np.array([.09,0.,.055])
    rest,carry = (grasp.projected_mask(view,p) for p in (surface,surface+delta))
    initial = np.zeros((200,200,3),np.uint8);initial[rest]=[184,160,123]
    final = np.zeros_like(initial);final[rest]=rest_rgb;final[carry]=carry_rgb
    before={'vision':{'cam_head':{'color':initial}}};after={'vision':{'cam_head':{'color':final}}}
    monkeypatch.setattr(grasp,'frozen_surface',lambda *a:(surface,{'preclose_overlap':.9}))
    monkeypatch.setattr(grasp.tools,'_view',lambda *a:view)
    monkeypatch.setattr(grasp,'observe',lambda *a:(view,[rest,carry],np.zeros_like(rest)))
    result=grasp.lift_from_camera(None,SimpleNamespace(query='selected'),before,after,'cam_head',delta,holding)
    assert result['status']==expected
