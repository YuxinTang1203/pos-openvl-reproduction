from dataclasses import dataclass
from types import SimpleNamespace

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


def fake_attempt(monkeypatch, descent, verdict):
    calls = []
    contact = [0., 0., .780]
    pregrasp = [0., 0., .865]
    initial = SimpleNamespace(tcp_pos=pregrasp, pitch=90., yaw=0., roll=0.)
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

    monkeypatch.setattr(grasp.tools, "preview_grasp_path", lambda *_a, **_kw: {
        "arm": "left", "angles_deg": [90., 0., 0.], "path": "line",
        "pregrasp_xyz": pregrasp, "contact_xyz": contact,
    })
    monkeypatch.setattr(grasp, "verify_bound_short_lift", verify)
    target = SimpleNamespace(center=contact)
    perception = SimpleNamespace(
        primitives=object(),
        host=SimpleNamespace(driver=SimpleNamespace(holding=lambda _arm: False)),
        grasp_reference=lambda _id: ({"instance_id": "7", "source_step": 0}, target),
        remeasure=remeasure,
    )
    return grasp.attempt(Robot(), perception, "7", arm="right", pitch=90., yaw=None, roll=0.), calls, updated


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
