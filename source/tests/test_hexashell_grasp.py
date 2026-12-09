from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean import hexashell_grasp as grasp


@dataclass
class Move:
    reached: bool = True
    blocked: bool = False
    truncated: bool = False


@dataclass
class Gripper:
    holding: bool = True


def fake_attempt(monkeypatch, descent, verdict, *, candidate_id=None):
    calls = []
    contact = [0., 0., .780]
    pregrasp = [0., 0., .865]
    initial = SimpleNamespace(tcp_pos=pregrasp, pitch=90., yaw=0., roll=0., joints=[0.] * 6, gripper=1.)
    hand = SimpleNamespace(**vars(initial))
    state = SimpleNamespace(truncated=False, arm=lambda _: hand)
    motion = iter((Move(), descent, Move()))
    updated = {"instance_id": "7", "center_xyz": [.03, 0., .780], "source_step": 12}

    def stateful(tool, kwargs, _build):
        calls.append((tool, kwargs))
        hand.tcp_pos = kwargs["xyz"]
        return next(motion)

    def close(arm, command):
        calls.append(("grip", (arm, command)))
        return Gripper()

    def remeasure(instance_id):
        calls.append(("remeasure", instance_id))
        return updated

    def verify(_, target, arm, start, end, holding):
        calls.append(("verify", (target, arm, end.tcp_pos[2], holding)))
        return {"status": verdict}

    class Robot:
        OPEN = -1
        CLOSE = 1
        _stateful = staticmethod(stateful)
        set_gripper = staticmethod(close)

        def state(self, step=-1):
            return state

    candidate = {
        "arm": "left", "angles_deg": [90., 0., 0.], "path": "line",
        "pregrasp_xyz": pregrasp, "contact_xyz": contact, "candidate_number": 1, "required_opening_m": .08,
    }
    monkeypatch.setattr(grasp.tools, "preview_grasp_path", lambda *_a, **_kw: {
        **candidate, "feasible": [candidate], "candidates": [],
    })
    monkeypatch.setattr(grasp, "verify_bound_short_lift", verify)
    target = SimpleNamespace(center=contact, top_z=.79, step=0)
    clearance = SimpleNamespace(chains={"left": SimpleNamespace(grasp_pose=lambda _q: None)},
                                opening_at=lambda _reading: .089,
                                contact_clearance=lambda _pose, opening: {})
    perception = SimpleNamespace(
        primitives=SimpleNamespace(),
        host=SimpleNamespace(driver=SimpleNamespace(holding=lambda _arm: False)),
        grasp_reference=lambda _id: ({"instance_id": "7", "source_step": 0}, target),
        grasp_clearance=lambda *_args, **_options: clearance,
        remeasure=remeasure,
    )
    return grasp.attempt(Robot(), perception, "7", arm="right", pitch=90., yaw=None, roll=0.,
                         candidate_id=candidate_id), calls, updated


@pytest.mark.parametrize("descent", (Move(blocked=True), Move(reached=False)))
def test_bad_descent_retracts_and_remeasures_before_any_close(monkeypatch, descent):
    report, calls, updated = fake_attempt(monkeypatch, descent, "confirmed")
    assert report["status"] == "descent_failed" and not report["closed"]
    assert [name for name, _ in calls] == ["move_pose", "move_pose", "move_pose", "remeasure"]
    assert all(k["gripper"] == -1 for _, k in calls[:3])
    assert calls[2][1]["xyz"] == calls[0][1]["xyz"]
    assert calls[3][1] == "7" and report["measurement"] == updated


@pytest.mark.parametrize("verdict", ("confirmed", "unknown", "wrong_object"))
def test_only_visual_evidence_can_confirm_the_short_lift(monkeypatch, verdict):
    report, calls, _ = fake_attempt(monkeypatch, Move(), verdict)
    assert [name for name, _ in calls] == ["move_pose", "move_pose", "grip", "move_pose", "verify"]
    assert calls[2][1] == ("left", 1)
    assert calls[3][1]["xyz"][2] - calls[1][1]["xyz"][2] == pytest.approx(.03)
    assert report["closed"] and report["status"] == verdict
    assert report["lift_verification"]["status"] == verdict


def test_stale_candidate_cannot_start_motion(monkeypatch):
    report, calls, _ = fake_attempt(monkeypatch, Move(), "confirmed", candidate_id="expired")
    assert report["status"] == "stale_grasp_preview" and not calls


def test_preflight_checks_contact_as_well_as_hover(monkeypatch):
    calls = []

    def native_plan(arm, q, pose, path, start_joints):
        calls.append((arm, q, path))
        if arm == "right" and path == "line":
            return [], None, "unreachable contact", None
        return [[1.] * 6], path, None, None

    state = SimpleNamespace(arm=lambda _arm: SimpleNamespace(joints=[0.] * 6))
    monkeypatch.setattr(grasp.tools, "_plan", native_plan)
    plan = grasp.tools.preview_grasp_path(state, state, [0., 0., .78],
                                          arms=["right", "left"], angles=(90., 0., 0.), approach_m=.085)
    assert plan["arm"] == "left" and plan["candidates"][0]["failed_stage"] == "descent"
    assert calls[-2:] == [("left", [0.] * 6, "auto"), ("left", [1.] * 6, "line")]


def test_preflight_ranks_clear_candidates_and_rejects_a_reachable_collision(monkeypatch):
    state = SimpleNamespace(arm=lambda _arm: SimpleNamespace(joints=[0.] * 6))
    monkeypatch.setattr(grasp.tools, "_plan", lambda _arm, q, pose, path, _starts: ([q], path, None, None))
    clearances = iter([{"reason": "finger_path_hits_measured_object"}, {"jaw_clearance_m": .002},
                       {"jaw_clearance_m": .005}, {"jaw_clearance_m": .001}] * 8)
    collision = SimpleNamespace(contact_offsets=lambda _rotation: [(0., 0.)],
                                table_clear_contact_z=lambda _rotation: 0.,
                                contact_clearance=lambda _pose: {},
                                path_clearance=lambda *_args, **_kwargs: next(clearances))
    plan = grasp.tools.preview_grasp_path(state, state, [0., 0., .78], arms=["left", "right"],
                                          angles=(45., 0., 0.), approach_m=.085, clearance=collision)
    assert plan["candidates"][0]["failed_stage"] == "finger_path"
    assert len(plan["feasible"]) > 1 and plan["feasible"][0]["jaw_clearance_m"] == .005
    assert plan["candidate_number"] == 1


def test_narrow_grasp_ranking_prioritizes_the_smallest_gap_along_the_path(monkeypatch):
    state = SimpleNamespace(arm=lambda _arm: SimpleNamespace(joints=[0.] * 6))
    monkeypatch.setattr(grasp.tools, "_plan", lambda arm, q, pose, path, starts: ([q], path, None, None))

    def path_clearance(arm, start, ways, *, closing):
        return {"target_uncertainty_m": .001, "required_clearance_m": 0.,
                **({"jaw_clearance_m": .00076, "sweep_clearance_m": .00003} if arm == "left"
                   else {"jaw_clearance_m": .00074, "sweep_clearance_m": .00079})}

    clearance = SimpleNamespace(contact_offsets=lambda _rotation: [(0., 0.)],
                                table_clear_contact_z=lambda _rotation: 0.,
                                contact_clearance=lambda _pose: {}, path_clearance=path_clearance)
    plan = grasp.tools.preview_grasp_path(state, state, [0., 0., .78], arms=["left", "right"],
                                          angles=(45., 0., 0.), approach_m=.085, clearance=clearance)
    assert plan["arm"] == "right"


def test_off_centre_contact_can_pass_when_the_centre_path_is_blocked(monkeypatch):
    state = SimpleNamespace(arm=lambda _arm: SimpleNamespace(joints=(0., 0., .9)))
    monkeypatch.setattr(grasp.tools, "_plan", lambda _arm, _q, pose, path, _starts: (
        [tuple(pose[:3, 3])], path, None, None,
    ))

    def path_clearance(_arm, _start, ways, *, closing):
        assert closing
        if ways[-1][0] < .019 or ways[-1][2] < .904:
            return {"reason": "finger_path_hits_table"}
        return {"jaw_clearance_m": .005, "sweep_clearance_m": .004}

    collision = SimpleNamespace(contact_offsets=lambda _rotation: [(0., 0.), (.02, 0.)],
                                table_clear_contact_z=lambda _rotation: .905,
                                contact_clearance=lambda _pose: {}, path_clearance=path_clearance)
    plan = grasp.tools.preview_grasp_path(state, state, [0., 0., .9], arms=["left"],
                                          angles=(90., 90., 0.), approach_m=.085, clearance=collision)
    assert plan["contact_xyz"] == pytest.approx((.02, 0., .905))
    assert plan["contact_offset_xy_m"] == pytest.approx((.02, 0.))
    assert plan["pregrasp_xyz"] == pytest.approx((.02, 0., .990))
    assert all(c["contact_offset_xy_m"] == [0., 0.] or c["contact_xyz"][2] == .9
               for c in plan["candidates"])


@pytest.mark.parametrize("yaw", (0., 90.))
def test_contact_offsets_follow_the_measured_footprint_across_the_jaws(yaw):
    pytest.importorskip("hexashell")
    from hexashell.motion.driver import Solid
    from hexashell.motion.rig import ROBODOJO
    from pyrualean.grasp_clearance import GraspClearance

    solid = Solid(1, "target", (.10, -.20), (.04, .02), yaw, False, .87, .93, 2)
    clearance = GraspClearance(ROBODOJO, {}, [solid], 1, 1.)
    rotation = grasp.kin.orientation(90., yaw, 0.)
    offsets = np.asarray(clearance.contact_offsets(rotation))
    assert offsets.shape == (5, 2)
    assert offsets[0] == pytest.approx((0., 0.))
    assert offsets @ rotation[:2, 1] == pytest.approx(np.zeros(len(offsets)))
    assert sorted(np.linalg.norm(offsets, axis=1)) == pytest.approx((0., .005, .005, .010, .010))
    tilted = grasp.kin.orientation(75., yaw, 0.)
    assert clearance.table_clear_contact_z(tilted) > clearance.table_clear_contact_z(rotation)
    assert (clearance.table_clear_contact_z(tilted) + np.min(clearance.fingers @ tilted[2])
            - ROBODOJO.table_z) == pytest.approx(.003)


def test_finger_screen_checks_actual_opening_and_an_obstacle_on_the_approach():
    pytest.importorskip("hexashell")
    from hexashell.motion.driver import Solid
    from hexashell.motion.rig import ROBODOJO
    from pyrualean.grasp_clearance import GraspClearance

    def pose(xyz):
        matrix = np.eye(4)
        matrix[:3, 3] = xyz
        return matrix

    chain = SimpleNamespace(grasp_pose=pose)
    target = Solid(1, "target", (.10, 0.), (.04, .05), 0., False, .87, .93, 2)
    obstacle = Solid(2, "neighbour", (0., .065), (.008, .008), 0., False, .89, .91, 2)
    clearance = GraspClearance(ROBODOJO, {"left": chain}, [target, obstacle], 1, 1.)
    assert clearance.contact_clearance(pose((.10, 0., .9)))["reason"] == "target_does_not_fit_open_jaws"
    check = clearance.path_clearance("left", (-.15, 0., .90), [(.05, 0., .90)])
    assert check["reason"] == "finger_path_too_close_to_object" and check["obstacle_id"] == "2"
    check = clearance.path_clearance("left", (0., 0., .90), [])
    assert check["reason"] == "finger_path_hits_measured_object" and check["clearance_m"] < 0.
    assert "reason" not in clearance.path_clearance("left", (-.15, 0., 1.), [(.05, 0., 1.)])
    finger_edge_y = clearance.upper[1, 1]
    close = Solid(4, "close neighbour", (0., finger_edge_y + .009), (.008, .008), 0., False, .89, .91, 2)
    clearance = GraspClearance(ROBODOJO, {"left": chain}, [target, close], 1, 1.)
    check = clearance.path_clearance("left", (-.15, 0., .90), [(.05, 0., .90)])
    assert check["reason"] == "finger_path_too_close_to_object" and check["obstacle_id"] == "4"
    assert check["clearance_m"] == pytest.approx(.001)
    assert check["clearance_m"] < check["required_clearance_m"]
    narrow_margin = Solid(3, "waffle", (.10, 0.), (.04, .04225), 0., False, .87, .93, 2)
    clearance = GraspClearance(ROBODOJO, {"left": chain}, [narrow_margin], 3, 2.3)
    assert clearance.contact_clearance(pose((.10, 0., .9)))["reason"] == "jaw_clearance_uncertain"


@pytest.mark.parametrize(("width", "error_mm", "allow_tight", "reason"), (
    (.0857, 1., False, None),
    (.087, 1., False, "jaw_clearance_uncertain"),
    (.0857, 2.3, False, "jaw_clearance_uncertain"),
    (.0857, None, False, "jaw_clearance_uncertain"),
    (.087, 1., True, None),
    (.090, 1., True, "target_does_not_fit_open_jaws"),
))
def test_target_and_table_clearance_are_checked_independently(width, error_mm, allow_tight, reason):
    pytest.importorskip("hexashell")
    from hexashell.motion.driver import Solid
    from hexashell.motion.rig import ROBODOJO
    from pyrualean.grasp_clearance import GraspClearance

    def pose(xyz):
        matrix = np.eye(4)
        matrix[:3, 3] = xyz
        return matrix

    chain = SimpleNamespace(grasp_pose=pose)
    target = Solid(1, "waffle", (.1, 0.), (.04, width / 2), 0., False, .87, .93, 3)
    clearance = GraspClearance(ROBODOJO, {"left": chain}, [target], 1, error_mm, allow_tight=allow_tight)
    fit = clearance.path_clearance("left", (.1, 0., .9), [], closing=True)
    assert fit.get("reason") == reason
    if reason is None:
        assert fit["required_clearance_m"] == pytest.approx(0. if allow_tight else .001)
        assert fit["target_uncertainty_m"] == pytest.approx(.001)
    near_table = ROBODOJO.table_z - clearance.lower[:, 2].min() + .00125
    check = clearance.path_clearance("left", (.1, 0., near_table), [])
    assert check["reason"] == "finger_path_too_close_to_table"
    assert check["required_clearance_m"] == pytest.approx(.0015)


def test_native_motion_rechecks_the_actual_joint_path_before_first_action(monkeypatch):
    joints = [0.] * 6
    state = {"left_arm_joint_state": joints, "left_ee_joint_state": [1.]}
    primitives = SimpleNamespace(env=SimpleNamespace(get_obs=lambda: {"state": state}),
                                 grasp_path_check=lambda *_: {"reason": "finger_path_hits_table"})
    def plan(arm, q, target, flipped, path, starts):
        return [(False, 0., [q], "line", target, None)], None

    monkeypatch.setattr(grasp.tools, "_pose_plans", plan)
    monkeypatch.setattr(grasp.tools, "_act", lambda *_: pytest.fail("A rejected path sent an action"))
    result = grasp.tools.move_pose(primitives, {"left": joints}, [-.1, -.2, .8], arm="left", gripper=-1)
    assert result["steps_used"] == 0 and not result["reached"]
    assert result["path_clearance"]["reason"] == "finger_path_hits_table"


def test_remeasurement_with_disagreeing_views_cannot_start_another_grasp():
    measurement = {"instance_id": "7", "notes": ["left out the head outline: it does not fit the others"]}
    perception = SimpleNamespace(grasp_reference=lambda instance: (measurement, object()))
    report = grasp.attempt(None, perception, "7", arm="right", pitch=90., yaw=None, roll=0.)
    assert report["status"] == "needs_observation" and report["reason"] == "cross_view_disagreement"
    assert not report["closed"] and report["measurement"] == measurement


def test_manual_tabletop_close_and_unverified_transport_are_guarded(monkeypatch):
    calls = []
    tool = lambda name, args, build: calls.append((name, args))
    hand = SimpleNamespace(tcp_pos=[0., 0., .82])
    robo = SimpleNamespace(OPEN=-1, CLOSE=1, _stateful=tool, state=lambda: SimpleNamespace(arm=lambda _: hand))
    thing = SimpleNamespace(id=7, found=True, on="table", center_xyz=[0., 0., .78], top=.79)
    gripping = set()
    perception = SimpleNamespace(scene=SimpleNamespace(things=lambda: [thing]),
                                 host=SimpleNamespace(driver=SimpleNamespace(squeezing=lambda a: a in gripping)))
    controller = grasp.GraspController(robo, perception)
    with pytest.raises(ValueError, match="grasp_instance"):
        robo._stateful("grip", {"arm": "left", "gripper": 1}, None)
    assert not calls

    def attempt(*_args, **_pose):
        robo._stateful("grip", {"arm": "left", "gripper": 1}, None)
        gripping.add("left")
        return {"arm": "left", "closed": True, "status": "unknown"}

    monkeypatch.setattr(grasp, "attempt", attempt)
    assert controller.grasp("7", arm="left")["status"] == "unknown"
    with pytest.raises(ValueError, match="verification is pending"):
        robo._stateful("move_pose", {"arm": "left", "gripper": 0, "xyz": [0., 0., 1.]}, None)
    with pytest.raises(ValueError, match="verification is pending"):
        robo._stateful("home", {"arm": "both"}, None)
    assert [name for name, _ in calls] == ["grip"]
    robo._stateful("grip", {"arm": "left", "gripper": -1}, None)
    robo._stateful("move_pose", {"arm": "left", "gripper": 0, "xyz": [0., 0., 1.]}, None)
    assert [name for name, _ in calls] == ["grip", "grip", "move_pose"]
