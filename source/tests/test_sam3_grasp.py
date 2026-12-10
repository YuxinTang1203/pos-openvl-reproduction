"""The instance-bound grasp transaction abstains when SAM evidence conflicts."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean import sam3_grasp as grasp
from pyrualean.hosts import robodojo_sight as sight


def box(r0, c0, r1, c1, shape=(100, 100)):
    mask = np.zeros(shape, dtype=bool)
    mask[r0:r1, c0:c1] = True
    return mask


def tabletop_view():
    intrinsics = np.array([[200, 0, 50], [0, 200, 50], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, 3] = [.05, -.08, 1.1]
    return sight.View(intrinsics, pose, shape=(100, 100))


def test_association_uses_mask_support_and_abstains_on_competitor():
    expected = box(20, 25, 45, 55)
    distractor = box(50, 40, 74, 61)
    assert grasp.associate(expected, [distractor, expected]) == (1, "matched", 1.)
    assert grasp.associate(expected, [distractor])[1] == "no_match"
    overlapping = [box(20, 20, 45, 50), box(20, 30, 45, 60)]
    assert grasp.associate(expected, overlapping)[1] == "ambiguous"
    assert grasp.associate(expected, [expected, expected.copy()])[1] == "matched"


@pytest.mark.parametrize("votes,closed,opening,expected", [
    (("unknown", "confirmed", "unknown"), True, .25, "confirmed"),
    (("stationary", "unknown", "unknown"), False, 0., "empty"),
    (("stationary", "unknown", "unknown"), True, .25, "wrong_object"),
    (("stationary", "confirmed", "unknown"), True, .25, "unknown"),
    (("stationary", "unknown", "unknown"), True, 0., "unknown"),
])
def test_bound_short_lift_combines_target_identity_and_finger_opening(
    monkeypatch, votes, closed, opening, expected
):
    target = SimpleNamespace(query="wooden block", surface=np.zeros((30, 3)))
    start = SimpleNamespace(tcp_pos=[0, 0, .78], joints=[0.] * 6)
    end = SimpleNamespace(tcp_pos=[0, 0, .84], joints=[0.] * 6, gripper=opening)
    primitives = SimpleNamespace(env=SimpleNamespace(get_obs=lambda: {}))
    readings = dict(zip(("cam_head", "cam_left_wrist", "cam_right_wrist"), votes, strict=True))
    monkeypatch.setattr(
        grasp, "compare_lift_view",
        lambda primitives, target, obs, camera, *args, **kw: {"status": readings[camera]},
    )
    report = grasp.verify_bound_short_lift(primitives, target, "left", start, end, closed)
    assert report["status"] == expected
    assert report["identity_query"] == target.query


@pytest.mark.parametrize("case,expected", [
    ("carried", "confirmed"), ("rest", "stationary"), ("both", "unknown"),
    ("none", "unknown"), ("empty_gripper", "unknown"),
])
def test_short_lift_discriminates_stationary_and_carried_masks(monkeypatch, case, expected):
    view = tabletop_view()
    empty = np.zeros(view.shape, dtype=bool)
    source = box(34, 51, 45, 65)
    rows, cols = np.nonzero(source)
    xy, _ = view.on_plane(rows, cols, .79)
    surface = np.column_stack((xy, np.full(len(xy), .79)))
    target = grasp.GraspTarget("block", "cam_head", 0, (0., 0., .78), .79, surface)
    # Oblique fixed camera. Its gripper-relative hypothesis separates image
    # regions after a predominantly upward displacement.
    delta = np.array([.024, 0., .04])
    carried = grasp.projected_mask(view, surface + delta)
    masks = {
        "carried": [carried], "rest": [source], "both": [source, carried],
        "none": [], "empty_gripper": [carried],
    }[case]
    monkeypatch.setattr(grasp.tools, "_obs", lambda primitives: "after")
    monkeypatch.setattr(grasp, "observe", lambda p, obs, camera, query:
                        (view, [source] if obs == "before" else masks, empty))
    primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: {"step": 11}))
    result = grasp.verify_lift(primitives, target, "before", delta, case != "empty_gripper")
    assert result["status"] == expected


def test_wrist_mismatch_never_closes_and_stale_binding_never_moves(monkeypatch):
    primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: {"step": 8}))
    target = grasp.GraspTarget("block", "cam_head", 8, (0., 0., .79), .8, np.ones((20, 3)))
    monkeypatch.setattr(grasp, "wrist_check", lambda *args: {"status": "ambiguous"})
    commands = []

    def move(xyz, command, path):
        commands.append(("move", command, path))
        return True

    report = grasp.execute(primitives, target, "left", [0., 0., .79], (90., 0., 0.),
                           move, lambda g: commands.append(("grip", g)), lambda: [], wrist=True)
    assert report["status"] == "wrist_unconfirmed" and not report["closed"]
    assert commands == [("grip", -1), ("move", -1, "auto")]
    primitives.env.get_status = lambda: {"step": 9}
    commands.clear()
    with pytest.raises(ValueError, match="changed"):
        grasp.execute(primitives, target, "left", [0., 0., .79], (90., 0., 0.),
                      move, lambda g: commands.append(("grip", g)), lambda: [], wrist=True)
    assert not commands


def test_wrist_offset_changes_contact_and_short_lift_preserves_xy(monkeypatch):
    primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: {"step": 5}))
    target = grasp.GraspTarget("block", "cam_head", 5, (0., 0., .79), .8, np.ones((20, 3)))
    monkeypatch.setattr(grasp, "wrist_check", lambda *args:
                        {"status": "matched", "delta_xy_m": [.005, -.003]})
    commands = []
    locations = []

    def move(xyz, command, path):
        locations.append(xyz.copy())
        return True

    def grip(command):
        commands.append(command)
        return command == 1

    report = grasp.execute(primitives, target, "right", [0., 0., .79], (90., 0., 0.),
                           move, grip, lambda: locations[-1], wrist=True)
    assert commands == [-1, 1]
    assert report["closed"] and report["holding"]
    assert locations[1] == pytest.approx([.005, -.003, .79])
    assert locations[2] == pytest.approx([.005, -.003, .83])


def test_single_mask_can_favor_carry_without_hiding_two_instance_conflict(monkeypatch):
    view = tabletop_view()
    robot = np.zeros(view.shape, dtype=bool)
    rest = box(30, 25, 55, 55)
    carry = box(30, 40, 55, 70)
    target = grasp.GraspTarget("block", "cam_head", 0, (0., 0., .78), .79, np.ones((20, 3)))

    def check(masks):
        projected = iter((rest, rest, carry))
        monkeypatch.setattr(grasp, "expected_region", lambda *args: next(projected))
        monkeypatch.setattr(grasp, "observe", lambda p, obs, camera, query:
                            (view, [rest] if obs == "pre" else masks, robot))
        return grasp.lift_from_camera(None, target, "pre", "post", "cam_head",
                                      np.array([0., 0., .04]), True)

    one = check([carry])
    assert one["status"] == "confirmed" and not one["competing_instances"]
    two = check([carry, rest])
    assert two["status"] == "unknown" and two["competing_instances"]


def test_carry_projection_follows_measured_wrist_rotation(monkeypatch):
    view = tabletop_view()
    source = box(34, 45, 44, 67)
    rows, cols = np.nonzero(source)
    xy, _ = view.on_plane(rows, cols, .79)
    surface = np.column_stack((xy, np.full(len(xy), .79)))
    target = grasp.GraspTarget("asymmetric target", "cam_head", 0, (0., 0., .78), .79, surface)
    start_tcp = np.array([.0585, -.0822, .80])
    delta = np.array([.024, 0., .045])
    rotate = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    carried = grasp.projected_mask(view, (surface - start_tcp) @ rotate.T + start_tcp + delta)
    robot = np.zeros(view.shape, dtype=bool)
    monkeypatch.setattr(grasp, "observe", lambda p, obs, camera, query:
                        (view, [source] if obs == "before" else [carried], robot))
    plain = grasp.lift_from_camera(None, target, "before", "after", "cam_head", delta, True)
    rigid = grasp.lift_from_camera(None, target, "before", "after", "cam_head", delta, True,
                                  rotation=rotate, start_tcp=start_tcp)
    assert plain["status"] == "unknown"
    assert rigid["status"] == "confirmed"


def test_occluded_carry_needs_positive_stationary_evidence(monkeypatch):
    view = tabletop_view()
    rest = box(20, 25, 40, 45)
    carry = box(55, 60, 75, 80)
    masks = []
    monkeypatch.setattr(grasp, "observe", lambda *args: (view, masks, carry))
    monkeypatch.setattr(grasp, "expected_region", lambda view, points, robot: rest if points is rest else None)
    monkeypatch.setattr(grasp, "projected_mask", lambda view, points: carry)
    target = SimpleNamespace(query="selected object")

    def check():
        return grasp.compare_lift_view(None, target, {}, "cam_left_wrist", rest, carry, True,
                                       min_overlap=.55, allow_occluded_carry=True)["status"]

    assert check() == "unknown"
    masks[:] = [rest]
    assert check() == "stationary"
    masks[:] = [box(20, 25, 38, 38)]
    assert check() == "unknown"


@pytest.mark.parametrize("occluded,expected", [(True, "unknown"), (False, "wrong_object")])
def test_bound_lift_cannot_vote_wrong_object_from_unobservable_carry(monkeypatch, occluded, expected):
    view = tabletop_view()
    rest, carry = box(20, 25, 40, 45), box(55, 60, 75, 80)
    robot = carry if occluded else np.zeros_like(carry)
    target = SimpleNamespace(query="selected", surface=np.full((30, 3), .78))
    monkeypatch.setattr(grasp, "observe", lambda *args: (view, [rest], robot))
    monkeypatch.setattr(grasp, "projected_mask", lambda view, points: rest if points is target.surface else carry)
    start = SimpleNamespace(tcp_pos=[0, 0, .78], joints=[0.] * 6)
    end = SimpleNamespace(tcp_pos=[0, 0, .81], joints=[0.] * 6, gripper=.2)
    report = grasp.verify_bound_short_lift(SimpleNamespace(env=SimpleNamespace(get_obs=lambda: {})),
                                          target, "left", start, end, True)
    assert report["status"] == expected
