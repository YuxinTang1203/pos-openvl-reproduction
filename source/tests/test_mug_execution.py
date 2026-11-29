"""Recovery is selected by the Fusion controller from ordinary observations and actions."""
from types import SimpleNamespace

import numpy as np

from pyrualean.arms import ArmResult
from pyrualean.mug_execution import MugExecution


def controller():
    execution = MugExecution.__new__(MugExecution)
    execution.focus = None
    execution.rack = None
    execution.holder = None
    execution.looked = []
    execution.recovered = []
    execution.shortfalls = []
    execution.restage = True
    execution.latest = None
    state = SimpleNamespace(truncated=False, step=3,
                            arm=lambda _: SimpleNamespace(gripper=1.))
    execution.robo = SimpleNamespace(state=lambda: state)
    native = SimpleNamespace(get_status=lambda: {"step": 10, "step_limit": 800})
    execution.helper = SimpleNamespace(primitives=SimpleNamespace(env=native))
    return execution


def reading():
    return SimpleNamespace(index=1, tool="locate", ok=True, stateful=False,
                           kwargs={"text_prompt": "white mug", "camera": "cam_head"},
                           summary={"center_xyz": [-.22, -.12, .809], "top_z": .85, "views": 2,
                                    "grasp_yaw": 15., "width_m": .063})


def attempted(index, *, yaw=0., blocked=False):
    return SimpleNamespace(index=index, tool="move_pose", ok=True, stateful=True,
                           kwargs={"xyz": [-.22, -.12, .82], "arm": "left", "pitch": 90., "yaw": yaw},
                           summary={"blocked": blocked, "ik_error": None if blocked else "unreachable"})


def test_ordinary_grounding_triggers_one_active_view_and_delivers_images():
    c = controller()
    c.kit = SimpleNamespace(_displayed=[])
    events = []
    c.helper.phases = SimpleNamespace(event=lambda *a, **kw: events.append((a, kw)))

    def inspect(center, top, arm, phase):
        assert arm == "left" and phase == "grasp"
        c.looked.append((phase, center))
        c.kit._displayed.append(np.zeros((2, 2, 3), dtype="uint8"))
        return {"status": "observed", "observation": {"frames": {
            "cam_right_wrist": {"display_label": "display_0"}}}}

    c.inspect = inspect
    result = c.after_cell(ArmResult({}), [reading()], "mug")
    assert result.result["mug_execution"]["views"] == {"cam_right_wrist": "mug_execution_0"}
    assert len(result.images) == 1 and len(events) == 1
    assert c.next_branch([reading()], "mug") is None


def test_physical_shortfall_routes_into_restage_once():
    c = controller()
    c.remember("white mug", "cam_head", [-.22, -.12, .809], .85, 15., .063, 1)
    c.looked.append(("grasp", c.focus[0]))
    c.recover = lambda *args: {"status": "staged"}
    name, execute = c.next_branch([attempted(2, blocked=True)], "mug")
    assert name == "restage" and execute()["status"] == "staged"
    assert c.next_branch([attempted(3, blocked=True)], "mug") is None


def test_ik_refusal_requires_distinct_attempts_and_no_direct_route():
    c = controller()
    c.remember("white mug", "cam_head", [-.22, -.12, .809], .85, 15., .063, 1)
    c.looked.append(("grasp", c.focus[0]))
    c.direct_reachable = lambda *args: True
    assert c.next_branch([attempted(2)], "mug") is None
    assert c.next_branch([attempted(3, yaw=45.)], "mug") is None
    c.direct_reachable = lambda *args: False
    assert c.next_branch([attempted(4, yaw=-45.)], "mug")[0] == "restage"


def test_blocked_move_stops_before_followup_and_is_processed_by_controller():
    import pytest

    from pyrualean.mug_execution import MugRecoveryBoundary

    c = controller()
    c.remember("white mug", "cam_head", [-.22, -.12, .809], .85, 15., .063, 1)
    c.looked.append(("grasp", c.focus[0]))
    records = [attempted(3, blocked=True)]
    c.robo._ledger = SimpleNamespace(records=records)

    def move_to(xyz, arm="left", gripper=0):
        return SimpleNamespace(blocked=True, truncated=False)

    c.robo.move_to = move_to
    c.install_contact_boundary()
    with pytest.raises(MugRecoveryBoundary):
        c.robo.move_to([-.22, -.12, .82], gripper=-1)
    assert c.paused_at == 3
    c.kit = SimpleNamespace(_displayed=[])
    c.helper.phases = SimpleNamespace(event=lambda *a, **kw: None)
    c.recover = lambda *args: {"status": "no_clear_reachable_pad"}
    result = c.after_cell(ArmResult({"exception": "MugRecoveryBoundary"}), records, "mug")
    assert "exception" not in result.result and result.result["cell_paused"]
    assert result.result["mug_execution"]["branch"] == "restage"


def test_move_routes_to_the_selected_white_mug_after_yellow_was_observed_last():
    c = controller()
    c.match_motion_target = True
    c.targets = []
    white = [-.443, -.0077, .7971]
    yellow = [.289, -.1385, .7991]
    c.remember("white mug", "cam_head", white, .8291, 4., .07, 2)
    c.remember("yellow cup", "cam_head", yellow, .8331, 8., .08, 19)
    c.looked = [("grasp", np.asarray(white)), ("grasp", np.asarray(yellow))]
    blocked = attempted(63, blocked=True)
    blocked.kwargs["xyz"] = [-.41898, .04698, .845]
    c.recover = lambda arm, center, *_: {"center": center.tolist()}
    name, execute = c.next_branch([blocked], "mug")
    assert name == "restage" and execute()["center"] == white
