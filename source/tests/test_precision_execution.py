from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean import precision_execution as precision


def test_surface_localization_keeps_outer_selected_mask_observer():
    calls = []
    mask = np.ones((3, 3), dtype=bool)
    outer = lambda *args: calls.append(("outer", args))
    primitives = SimpleNamespace(selected_mask_observer=outer)
    guard = precision.PrecisionExecution.__new__(precision.PrecisionExecution)
    guard.primitives = primitives
    guard.surfaces = SimpleNamespace(selected=None, capture=lambda *args: calls.append(("surface", args)),
                                     bind=lambda *args: None)
    guard.references = deque()
    guard.robo = SimpleNamespace(state=lambda: SimpleNamespace(step=5))
    guard.phases = SimpleNamespace(event=lambda *args, **kw: None)

    def native(query):
        primitives.selected_mask_observer("RGB", "cam_head", mask)
        return SimpleNamespace(found=True, center_xyz=[.1, .1, .8], top_z=.82, views=2, note=None)

    locate = guard.wrap_locate("locate_candidate", native)
    assert locate("block").found
    assert calls == [("outer", ("RGB", "cam_head", mask)), ("surface", ("RGB", "cam_head", mask))]
    assert primitives.selected_mask_observer is outer


def test_candidate_localization_preserves_identity_for_the_short_lift(monkeypatch):
    guard = precision.PrecisionExecution.__new__(precision.PrecisionExecution)
    guard.primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: {"step": 37}))
    guard.contact_execution, guard.legacy_feedback = True, False
    guard.references, guard.lift_targets = deque(maxlen=8), {}
    guard.evidence_adapter = SimpleNamespace(
        groundings={"binding": {"data": {"query": "the purple block"}}}
    )
    guard.robo = SimpleNamespace(state=lambda: SimpleNamespace(step=5))
    guard.phases = SimpleNamespace(event=lambda *args, **kwargs: None)
    observations = {"rgb": "selected observation"}
    mask = np.ones((10, 10), dtype=bool)
    saved = SimpleNamespace(query="the purple block")

    def bind(primitives, obs, camera, selected, query, point, top_z, step):
        assert obs is observations and camera == "cam_head"
        np.testing.assert_array_equal(selected, mask)
        assert query == saved.query and step == 37
        return saved

    def native(binding_id, candidate_number):
        guard.primitives.selected_mask_observer(observations, "cam_head", mask)
        return SimpleNamespace(found=True, center_xyz=[.1, -.1, .78], top_z=.795,
                               views=2, note=None)

    monkeypatch.setattr("pyrualean.sam3_grasp.bind", bind)
    guard.wrap_locate("locate_candidate", native)("binding", 1)
    reference = guard.references[0]
    assert reference["identity_query"] == saved.query
    assert reference["step"] == 5
    assert guard.lift_targets[id(reference)] is saved


def test_native_move_hook_reobserves_and_refines_before_the_original_move(monkeypatch):
    calls = []
    start = SimpleNamespace(tcp_pos=[.2, -.1, .89])
    state = SimpleNamespace(step=7, truncated=False, arm=lambda _: start)
    report = []

    def move(xyz, **kwargs):
        calls.append((xyz, kwargs))
        return SimpleNamespace(final_xyz=xyz, reached=True, ik_error=None, blocked=False, steps_used=2)

    primitives = SimpleNamespace()
    toolkit = SimpleNamespace(_primitives=primitives)
    robot = SimpleNamespace(move_to=move, state=lambda: state, _backend=SimpleNamespace(toolkit=toolkit),
                            locate=lambda _: SimpleNamespace(found=True, center_xyz=[.2, -.1, .785],
                                                             top_z=.8, views=2, note=None))
    phases = SimpleNamespace(stamp=lambda: (7, 6), event=lambda kind, **row: report.append((kind, row)))
    guard = precision.PrecisionExecution(SimpleNamespace(robo=robot), SimpleNamespace(phases=phases))
    monkeypatch.setattr(precision.tools, "_obs", lambda _: object())
    observed = []

    def measure(_, camera, seed):
        observed.append(camera)
        return {"camera": camera, "status": "measured", "xyz_m": [.207, -.098, .785]}

    monkeypatch.setattr(guard, "measure", measure)
    robot.locate("target")
    robot.move_to([.2, -.1, .92], arm="right")
    assert observed == []
    robot.move_to([.201, -.102, .79], arm="right", gripper=1, path="line")
    assert observed == ["cam_head", "cam_right_wrist"]
    np.testing.assert_allclose(calls[-1][0], [.208, -.100, .79])
    assert calls[-1][1]["gripper"] == 1
    assert report[-1][1]["motion_status"] == "at_tolerance"

    monkeypatch.setattr(guard, "measure", lambda _, camera, seed: {
        "camera": camera, "status": "measured", "xyz_m": [.25, -.1, .785],
    })
    with pytest.raises(precision.PrecisionEvidenceConflict):
        robot.move_to([.201, -.102, .79], arm="right")
    assert len(calls) == 2
    assert report[-1][1]["motion_status"] == "not_executed"


def test_edge_cases_do_not_invent_a_target_or_correct_one_view():
    one = {"camera": "head", "status": "measured", "xyz_m": [.2, -.1, .79]}
    second = {"camera": "wrist", "status": "measured", "xyz_m": [.201, -.1, .79]}
    assert precision.assess_refinement(None, [one, second]) == ("region_agrees_identity_unknown", None)
    assert precision.assess_refinement(one, [one]) == ("uncertain", None)
    assert precision.choose_reference([one, {"xyz_m": [.224, -.1, .79]}], [.212, -.1, .79]) is None


def test_incomplete_pair_uses_the_third_camera_before_moving(monkeypatch):
    guard = object.__new__(precision.PrecisionExecution)
    guard.active_view = True
    guard.view_attempts = set()
    seen = []

    def read(cameras, seed):
        seen.append(cameras)
        return [{"camera": camera, "status": "unavailable"} if camera == "cam_right_wrist" else
                {"camera": camera, "status": "measured", "xyz_m": [.207, -.10, .79]}
                for camera in cameras]

    monkeypatch.setattr(guard, "read_views", read)
    monkeypatch.setattr(guard, "reposition", lambda *_: pytest.fail("another camera already supplied evidence"))
    reference = {"xyz_m": [.2, -.10, .79], "top_z_m": .80}
    _, status, shift, followup = guard.collect([.2, -.10, .79], "right", reference)
    assert seen == [("cam_head", "cam_right_wrist"), ("cam_left_wrist",)]
    assert status == "refined"
    np.testing.assert_allclose(shift, [.007, 0])
    assert [view["kind"] for view in followup] == ["alternate_camera"]


def test_visibility_failure_rechecks_with_a_different_wrist_pose(monkeypatch):
    guard = object.__new__(precision.PrecisionExecution)
    guard.active_view = True
    guard.view_attempts = set()
    guard.robo = SimpleNamespace(state=lambda: SimpleNamespace(
        arm=lambda _: SimpleNamespace(gripper=.25, tcp_pos=[.2, -.1, .9])
    ))
    monkeypatch.setattr(guard, "read_views", lambda cameras, _: [
        {"camera": camera, "status": "unavailable"} for camera in cameras
    ])
    monkeypatch.setattr(guard, "reposition", lambda *args: {
        "kind": "active_wrist", "status": "restored",
        "measurements": [{"camera": camera, "status": "measured", "xyz_m": [.207, -.1, .78]}
                         for camera in ("cam_head", "cam_left_wrist")],
    })
    reference = {"xyz_m": [.2, -.1, .78], "top_z_m": .8}
    _, status, shift, followup = guard.collect([.2, -.1, .79], "right", reference)
    assert status == "refined" and len(followup) == 2
    np.testing.assert_allclose(shift, [.007, 0])
    assert guard.collect([.2, -.1, .79], "right", reference)[1] == "uncertain"


@pytest.mark.parametrize("first_vote,track_vote,semantic_vote,expected", [
    ("contradicted","confirmed","confirmed","contradicted"),
    ("unknown","confirmed","stationary","confirmed"),
    ("unknown","unknown","confirmed","confirmed"),
    ("unknown","unknown","stationary","unknown"),
])
def test_contact_hook_corrects_height_and_attaches_following_object_evidence(monkeypatch, first_vote, track_vote, semantic_vote, expected):
    from pyrualean import contact_motion
    from pyrualean.robodojo import Move

    arm = SimpleNamespace(tcp_pos=[.1, .04, .9], gripper=1.)
    state = SimpleNamespace(step=0, truncated=False, arm=lambda _: arm)

    def native(xyz, **params):
        start = arm.tcp_pos
        arm.tcp_pos = xyz
        state.step += 1
        return Move(params["arm"], tuple(xyz), tuple(start), tuple(xyz), 0., 0., 70., 0., 0.,
                    True, "line", None, None, None, 1, False)

    robot = SimpleNamespace(move_to=native, state=lambda: state, home=lambda arm: None,
                            set_gripper=lambda arm, gripper, opening: None,
                            _backend=SimpleNamespace(toolkit=SimpleNamespace(_primitives=SimpleNamespace())))
    phases = SimpleNamespace(event=lambda *a, **kw: None)
    guard = precision.PrecisionExecution(SimpleNamespace(robo=robot), SimpleNamespace(phases=phases),
                                         contact_execution=True)
    guard.references.append({"target": "item", "identity_query":"item", "xyz_m": [.1,.04,.782], "top_z_m": .8,
                             "views": 2, "step": 0})
    monkeypatch.setattr(guard, "collect", lambda *args: ([], "uncertain", None, []))
    monkeypatch.setattr(contact_motion, "feasible_params", lambda arm, xyz, params: params)
    from pyrualean.multiview_lift import LiftEvidence
    clip = SimpleNamespace(append=lambda obs: None, verify=lambda travel: {"status":track_vote})
    monkeypatch.setattr(LiftEvidence,"begin",lambda *args: clip)
    monkeypatch.setattr("pyrualean.multiview_lift.verify_identity",lambda evidence,*args: evidence)
    monkeypatch.setattr("pyrualean.semantic_lift.check",lambda *args: {"status":semantic_vote})
    track = SimpleNamespace(update=lambda _: None, status=lambda kind,travel: first_vote, last={})
    monkeypatch.setattr(contact_motion, "start_surface", lambda *_: track)
    monkeypatch.setattr(contact_motion, "displacement", lambda *_: np.array([0.,0.]))
    moved = robot.move_to([.1,.04,.810], arm="left", gripper=-1, operation="grasp")
    assert moved.final_xyz[2] == .782
    robot.set_gripper("left", 1)
    lifted = robot.move_to([.1,.04,.90], arm="left", gripper=1)
    assert lifted.contact_result["status"] == expected
    assert ("multiview_lift" in lifted.contact_result["visual_evidence"]) == (first_vote=="unknown")

    guard.references.clear()
    started = []
    monkeypatch.setattr(contact_motion, "start_surface",
                        lambda primitives, xyz, kind: started.append(kind) or track)
    robot.move_to([.1,.04,.78], arm="left", gripper=1)
    assert started == ["press"]
    retreat = robot.move_to([.1,.04,.90], arm="left", gripper=1)
    assert retreat.contact_result["confirmed_cycles"] == 0


def test_press_requires_down_and_return_in_images():
    from pyrualean.contact_motion import event_status, projected_shift

    point = np.array([-.15, -.17, .80])
    down = projected_shift(point, np.array([0., 0., -.015]))
    assert event_status("press", point, down, np.zeros(2), None) == "confirmed"
    assert event_status("press", point, down, down, None) == "contradicted"
    assert event_status("press", point, None, np.zeros(2), None) == "unknown"


def test_diagonal_descent_observes_frames_without_refining_the_motion(monkeypatch):
    from pyrualean import contact_motion
    from pyrualean.robodojo import Move

    primitives = SimpleNamespace()
    arm = SimpleNamespace(tcp_pos=[-.30, -.21, .92])
    state = SimpleNamespace(step=0, truncated=False, arm=lambda _: arm)
    samples, commands = [], []
    track = SimpleNamespace(last={}, update=lambda image, travel: samples.append(image),
                            status=lambda kind, travel: "confirmed")

    def native(xyz, **params):
        commands.append((list(xyz), params.copy()))
        start = tuple(arm.tcp_pos)
        arm.tcp_pos = xyz
        state.step += 1
        for image in (1, 2):
            primitives.contact_frame({"vision":{"cam_head":{"color":image}}})
        return Move("left",tuple(xyz),start,tuple(xyz),0.,0.,90.,0.,0.,True,"line",
                    None,None,None,2,False)

    robot = SimpleNamespace(move_to=native, state=lambda: state, home=lambda _: None,
                            set_gripper=lambda *args: None,
                            _backend=SimpleNamespace(toolkit=SimpleNamespace(_primitives=primitives)))
    guard = precision.PrecisionExecution(SimpleNamespace(robo=robot),
                                         SimpleNamespace(phases=SimpleNamespace(event=lambda *a,**kw: None)),
                                         contact_execution=True)
    monkeypatch.setattr(guard, "collect", lambda *args: pytest.fail("motion refinement was invoked"))
    monkeypatch.setattr(contact_motion, "start_surface", lambda *args: track)
    goal = [-.145,-.173,.782]
    robot.move_to(goal, arm="left", pitch=90., path="line")
    result = robot.move_to([*goal[:2],.95], arm="left")
    assert commands[0][0] == goal and commands[0][1]["path"] == "line"
    assert samples == [1,2,1,2] and primitives.contact_frame is None
    assert result.contact_result["confirmed_cycles"] == 1


@pytest.mark.parametrize("endpoint, expected", [
    ([0.0, 0.0, 0.09], "confirmed"),
    ([0.08, 0.0, 0.07], "unknown"),
    ([0.0, 0.0, 0.001], "unknown"),
    (None, "unknown"),
])
def test_multiview_lift_requires_visible_target_following_the_hand(endpoint, expected):
    from pyrualean.multiview_lift import assess

    track = {"displacement_m": [[0., 0., 0.], endpoint], "views": [0, 2]}
    assert assess(track, np.array([0., 0., .10]))["status"] == expected

def test_text_locate_recovers_default_view_without_changing_an_explicit_camera():
    from collections import deque
    guard = object.__new__(precision.PrecisionExecution)
    guard.contact_execution, guard.legacy_feedback = True,False
    guard.references=deque()
    guard.robo=SimpleNamespace(state=lambda:SimpleNamespace(step=0))
    guard.phases=SimpleNamespace(event=lambda *a,**k:None)
    cameras=[]
    def native(text_prompt,camera="cam_head"):
        cameras.append(camera)
        found=camera=="cam_left_wrist"
        return SimpleNamespace(found=found,center_xyz=[0,0,.8] if found else None,
                               top_z=.81,views=1,note=None)
    locate=guard.wrap_locate("locate",native)
    assert locate("item").found
    assert cameras==["cam_head","cam_left_wrist"]
    cameras.clear()
    assert not locate("item",camera="cam_head").found
    assert cameras==["cam_head"]


@pytest.mark.parametrize("votes,status",[
    (["carried","carried","missing"],"confirmed"),
    (["carried","carried","stationary"],"unknown"),
    (["carried","ambiguous","missing"],"unknown"),
])
def test_lift_identity_requires_agreement_without_stationary_evidence(monkeypatch,votes,status):
    from pyrualean import multiview_lift as mv
    obs={"state":{}, "vision":{cam:{"color":np.array([i])} for i,cam in enumerate(mv.CAMERAS)}}
    camera=SimpleNamespace(shape=(5,5),project=lambda pts:(np.array([1.,3.]),np.array([1.,3.]),np.ones(2)))
    monkeypatch.setattr(mv.tools,"_view",lambda *args:camera)
    def segment(image,**kwargs):
        vote=votes[int(image[0])]
        mask=np.zeros((5,5),bool)
        mask[1,1]=vote in ("stationary","ambiguous")
        mask[3,3]=vote in ("carried","ambiguous")
        return SimpleNamespace(found=vote!="missing",mask=mask)
    primitives=SimpleNamespace(env=SimpleNamespace(get_obs=lambda:obs),
                               sam3_client=SimpleNamespace(segment=segment))
    result=mv.verify_identity({"status":"confirmed","tcp_motion_m":[0.,0.,.1]},primitives,np.zeros(3),"target")
    assert result["status"]==status


def test_selected_pixel_guess_is_checked_from_another_pose(monkeypatch):
    guard = object.__new__(precision.PrecisionExecution)
    calls = []
    seed = np.array([0., -.1, .815])
    ref = dict(xyz_m=seed.tolist(), camera="cam_head", pixel_rc=[8, 9])
    guard.primitives = object()
    guard.phases = SimpleNamespace(camera_meta=lambda camera: None, event=lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(precision, "calibrated_view", lambda meta: SimpleNamespace(project=lambda pt: (8,9,.3)))
    results = iter([dict(views=1, surface="object", world_xyz=seed.tolist()),
                    dict(views=2, surface="object", world_xyz=[0.,-.097,.802])])
    monkeypatch.setattr(precision.tools, "probe", lambda *a, **kw: next(results))
    def reposition(idle, holder, point, cameras, observe):
        assert (idle, holder) == ("left", "right")
        return dict(status="restored", observation=observe())
    guard.reposition = reposition
    np.testing.assert_allclose(guard.verify_pixel_height(ref, "right"), [0., .003, -.013])
    assert calls[-1]["accepted"]
    monkeypatch.setattr(precision.tools, "probe", lambda *a, **kw: dict(views=1, surface="object"))
    with pytest.raises(precision.PrecisionEvidenceConflict):
        guard.verify_pixel_height(ref, "right")
    assert not calls[-1]["accepted"]


def test_press_cycle_cannot_use_peak_observed_only_during_withdrawal():
    from pyrualean.contact_motion import press_cycle_status
    track = SimpleNamespace(valid=True, current=.25, peak=3.)
    assert press_cycle_status(track, 0.) == "unknown"
    assert press_cycle_status(track, 3.) == "confirmed"
    track.current = 2.5
    assert press_cycle_status(track, 3.) == "contradicted"
    track.current = None
    assert press_cycle_status(track, 3.) == "unknown"
