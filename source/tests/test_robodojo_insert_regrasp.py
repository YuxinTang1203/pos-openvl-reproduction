"""Regression coverage for regrasp gating and the RGB-selected tabletop set-down."""
from types import SimpleNamespace

import numpy as np

from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.robodojo_insert_regrasp import (
    TRANSPORT_STEP_M, grasp_and_return, lift_is_stable, nearby_tube, plan_setdown,
    recover_insert_grasp, supported_grasp, transport_waypoints, wrist_grasp_correction,
)


def test_only_unrecoverable_large_tilt_triggers_tabletop_motion():
    # A small tilt or an unavailable measurement must return before reading the robot.
    robot = object()
    for status, tilt in (("no_reachable_correction", 6.), ("measurement_unavailable", 30.)):
        result = recover_insert_grasp(robot, {"status": status, "held_tube": {"tilt_deg": tilt}},
                                      [.07, .01, .825], ())
        assert result == {"status": "not_applicable", "motions": [], "alignment": None}


def test_regrasp_rejects_ambiguous_tubes_near_the_drop_area():
    first = {"center_xy_m": [.22, -.29]}
    second = {"center_xy_m": [.24, -.29]}
    assert nearby_tube([first, second], [.22, -.30]) is None
    assert nearby_tube([first, second], [.215, -.30]) is None
    assert nearby_tube([first], [.22, -.30]) is first
    assert nearby_tube([first], [.22, -.15]) is None
    assert nearby_tube([first], [.22, -.38], radius=.105) is first


def test_setdown_lifts_clear_of_the_rack_and_uses_a_free_patch():
    tcp = np.array([.070, .018, .970])
    rotation = kin.orientation(-24.7, -.51, 2.42)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, tcp
    start = kin.best_solution("right", transform, [0.] * 6)
    state = SimpleNamespace(joints=start.q, eef_quat=kin.quat_wxyz(rotation), tcp_pos=tcp)
    tilt = np.deg2rad(22)
    held = {"axis_local": rotation.T @ [0, np.sin(tilt), np.cos(tilt)],
            "tip_offset_local_m": rotation.T @ (np.array([.070, -.008, .911]) - tcp)}
    occupied = [{"center_xy_m": [.22, -.30]}]

    plan = plan_setdown(state, held, occupied)

    assert plan is not None
    assert plan["lift"][2] >= .973
    assert plan["above"][2] >= plan["release"][2] + .11 - 1e-8
    assert np.linalg.norm(np.asarray(plan["pad_xy_m"]) - occupied[0]["center_xy_m"]) >= .114
    axis = kin.orientation(*plan["release_angles"]) @ held["axis_local"]
    np.testing.assert_allclose(axis, plan["release_axis_xyz"], atol=1e-6)


def test_supported_grasp_is_below_cap_and_jaws_close_across_body():
    centre = np.array([.22, -.27])
    capward = np.array([.6, .8])
    point, yaw = supported_grasp({"center_xy_m": centre, "cap_direction_xy": [.5, .866],
                                  "body_direction_xy": capward})
    np.testing.assert_allclose(point - centre, .028 * capward)
    rotation = kin.orientation(90, yaw, 0)
    np.testing.assert_allclose(rotation[:2, 2], capward)
    assert abs(rotation[:2, 1] @ capward) < 1e-8


def test_pregrasp_wrist_adjustment_updates_descent_and_lift_targets():
    tube = {"center_xy_m": [.22, -.27], "cap_direction_xy": [1., 0.]}
    wrist_tube = {**tube, "center_xy_m": [.224, -.272]}

    for refine in (False, True):
        calls = []

        def move(xyz, **options):
            calls.append(("move", xyz))
            # Stop at the first carry move, after the pickup and lift.
            return SimpleNamespace(reached=options["pitch"] != 55., blocked=False,
                                   ik_error=None, final_xyz=xyz)

        def find(camera):
            calls.append(("observe", camera))
            return [wrist_tube]

        def grip(arm, position):
            calls.append(("close", arm))
            return SimpleNamespace(holding=True, opening=.23)

        robot = SimpleNamespace(move_to=move, set_gripper=grip, find_resting_insert_tubes=find)
        result = grasp_and_return(robot, tube, [.07, .01, .825], (), wrist_refine=refine)
        assert result["status"] == "return_blocked"
        expected_xy, _ = supported_grasp(wrist_tube if refine else tube)
        close = calls.index(("close", "right"))
        np.testing.assert_allclose(calls[close - 1][1][:2], expected_xy)
        np.testing.assert_allclose(calls[close + 1][1][:2], expected_xy)
        if refine:
            assert calls[1] == ("observe", "cam_right_wrist")
            assert result["wrist_refinement"][0]["status"] == "applied"
        else:
            assert all(action != "observe" for action, _ in calls)


def test_wrist_correction_rejects_ambiguous_or_inconsistent_measurements():
    tube = {"center_xy_m": [.22, -.27], "cap_direction_xy": [1., 0.]}
    other = {**tube, "center_xy_m": [.23, -.27]}
    reversed_cap = {**tube, "cap_direction_xy": [-1., 0.]}
    point, yaw = supported_grasp(tube)

    for candidates, status in (([tube, other], "tube_not_confirmed"),
                               ([reversed_cap], "outside_correction_bounds")):
        robot = SimpleNamespace(find_resting_insert_tubes=lambda camera: candidates)
        assert wrist_grasp_correction(robot, tube, point, yaw)["status"] == status


def test_component_correction_uses_cap_and_body_evidence_independently():
    tube = {"center_xy_m": [.22, -.27], "cap_direction_xy": [1., 0.],
            "cap_center_xy_m": [.27, -.27]}
    angle = np.deg2rad(2.)
    wrist_tube = {**tube, "center_xy_m": [.225, -.268], "body_fit_rms_m": .0007,
                  "body_direction_xy": [np.cos(angle), np.sin(angle)]}
    robot = SimpleNamespace(find_resting_insert_tubes=lambda camera: [wrist_tube])
    point, yaw = supported_grasp(tube)

    correction = wrist_grasp_correction(robot, tube, point, yaw, components=True)
    assert correction["components"]["axial"]["status"] == "insufficient_evidence"
    assert correction["components"]["lateral"]["status"] == "applied"
    assert correction["components"]["yaw"]["status"] == "applied"
    assert correction["xy_m"][0] == point[0]
    assert abs(correction["yaw_deg"] - (yaw + 2.)) < 1e-8

    wrist_tube.update(cap_center_xy_m=[.275, -.27], body_fit_rms_m=.004)
    correction = wrist_grasp_correction(robot, tube, point, yaw, components=True)
    assert correction["components"]["axial"]["status"] == "applied"
    assert correction["components"]["lateral"]["status"] == "insufficient_evidence"
    assert correction["components"]["yaw"]["status"] == "insufficient_evidence"
    assert correction["xy_m"][1] == point[1]
    assert correction["yaw_deg"] == yaw


def test_lift_verification_rejects_slip_even_with_an_upright_axis():
    before = {"axis_local": [0, 0, 1], "tip_local_m": [0, 0, -.087], "tilt_deg": 2}
    stable = {**before, "tip_local_m": [0, .002, -.088], "tilt_deg": 3}
    slid = {**stable, "tip_local_m": [0, 0, -.102]}
    assert lift_is_stable(before, stable)
    assert not lift_is_stable(before, slid)
    assert not lift_is_stable(before, {**stable, "tilt_deg": 15})
    assert not lift_is_stable(before, None)


def test_transport_starts_and_stops_gently_at_constant_height():
    start = [.14, -.105, .986]
    end = [.073, .003, .986]
    waypoints = transport_waypoints(start, end)
    steps = np.linalg.norm(np.diff(np.vstack([start, waypoints]), axis=0), axis=1)
    assert max(steps) <= TRANSPORT_STEP_M
    assert steps[0] < max(steps) / 3 and steps[-1] < max(steps) / 3
    np.testing.assert_allclose(waypoints[:, 2], .986)
    np.testing.assert_allclose(waypoints[-1], end)
