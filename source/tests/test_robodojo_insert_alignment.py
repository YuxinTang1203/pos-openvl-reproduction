"""Geometry regressions for the pre-insertion RGB correction."""
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.robodojo_insert_alignment import (
    CAP_MIDPOINT_M, fit_held_tube, fit_rack_slot, project_cap, upright_rotation,
)
from pyrualean import robodojo_insert_control as control
from pyrualean.robodojo_insert_control import correction_pose
from tests.test_phase_tools import metadata


def test_two_cap_silhouettes_recover_a_tilted_tube():
    views = [calibrated_view(metadata(x)) for x in (-.25, .22)]
    tip = np.array([.06, -.04, -1.05])
    axis = np.array([.15, -.50, .85])
    axis /= np.linalg.norm(axis)
    center = tip + CAP_MIDPOINT_M * axis
    samples = [{
        "centre_rc": np.asarray(view.project(center)[:2]).tolist(),
        "support_px": project_cap(view, center, axis).tolist(),
    } for view in views]

    fit = fit_held_tube(views, samples, tip + .06 * axis)
    assert fit["status"] == "ok"
    np.testing.assert_allclose(fit["tip_xyz_m"], tip, atol=1e-5)
    np.testing.assert_allclose(fit["axis_xyz"], axis, atol=1e-5)


def test_rack_lattice_measures_the_occluded_target_cell():
    views = [calibrated_view(metadata(x)) for x in (-.25, .22)]
    target = np.array([.06, -.04, -1.05])
    target_hint = target + [.002, .001, .003]
    yaw = np.deg2rad(8)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    grid = np.array([[-1, 0], [-2, 0], [-1, 1], [-2, 1], [0, 1]]) * .036
    holes = np.c_[target[:2] + grid @ rotation.T, np.full(len(grid), target[2])]
    rims = [np.column_stack(view.project(holes)[:2]) for view in views]

    fit = fit_rack_slot(views, rims, target_hint)
    assert fit["status"] == "ok" and fit["matched_cells"] == len(holes)
    np.testing.assert_allclose(fit["xyz_m"], target, atol=1e-5)


def test_upright_rotation_corrects_tilt_in_bounded_increments():
    angle = np.deg2rad(52)
    axis = np.array([0., np.sin(angle), np.cos(angle)])
    correction = upright_rotation(axis, np.eye(3), max_degrees=20)
    corrected = correction @ axis
    np.testing.assert_allclose(corrected[2], np.cos(np.deg2rad(32)), atol=1e-8)
    correction = upright_rotation(corrected, np.eye(3), max_degrees=40)
    np.testing.assert_allclose(correction @ corrected, [0, 0, 1], atol=1e-8)


def test_large_tilt_can_be_corrected_with_clearance_and_reachable_wrist_pose():
    slot = np.array([.0735, .0036, .824])
    tcp = np.array([.073, .003, .906])
    tip = np.array([.074, -.027, .882])
    axis = np.array([-.032, .576, .817])
    axis /= np.linalg.norm(axis)
    original = kin.orientation(0, 0, 0)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = original, tcp
    initial = kin.best_solution("right", transform, [0.] * 6)
    state = SimpleNamespace(tcp_pos=tcp, eef_quat=kin.quat_wxyz(original), joints=initial.q)
    offset = original.T @ (tip - tcp)

    target, angles = correction_pose("right", state, slot, offset, axis,
                                     np.degrees(np.arccos(axis[2])), tip[2] - slot[2])

    correction = kin.orientation(*angles)
    assert (correction @ original.T @ axis)[2] > axis[2]
    assert (target + correction @ offset)[2] >= tip[2] - 1e-6
    assert np.linalg.norm(np.asarray(target)[:2] - tcp[:2]) <= .028 + 1e-6


@pytest.mark.parametrize(("slip", "cap_status", "status"), [
    (0., None, "ok"),
    (.007, None, "grasp_slipped_on_first_descent"),
    (None, None, "first_descent_measurement_unavailable"),
    (.014, "slipped", "cap_slip_confirmed_during_approach"),
    (.014, "unconfirmed", "ok"),
])
def test_first_descent_compares_fresh_rgb_in_the_holder_frame(monkeypatch, slip, cap_status, status):
    slot = np.array([.07, .01, .825])
    arm = SimpleNamespace(tcp_pos=slot + [0., 0., .13], eef_quat=[1., 0., 0., 0.])
    reached = SimpleNamespace(reached=True, blocked=False, ik_error=None)
    events = []
    records = []
    holder_moves = 0
    step = 0

    def move(xyz, **options):
        nonlocal holder_moves, step
        step += 1
        events.append(("move", options["arm"]))
        if options["arm"] == "right":
            holder_moves += 1
            arm.tcp_pos = np.array(xyz)
        return reached

    def observe(camera, *, tube_hint, slot_hint, **options):
        events.append(("observe", camera))
        records.append((tube_hint, slot_hint, holder_moves))
        return {"observation_id": len(records) - 1, "alignment_visible": ["tube_tip"]}

    def measure(ids):
        samples = [records[index] for index in ids]
        if samples[0][1] is not None and samples[1][1] is not None:
            return {"points": {"slot": {"status": "ok", "xyz_m": slot}}}
        assert samples[0][2] == samples[1][2] == holder_moves
        if holder_moves and slip is None:
            return {"points": {"tube_tip": {"status": "unknown"}}}
        tip = (arm.tcp_pos + [0., 0., -.085 + (slip if holder_moves else 0.)]).tolist()
        return {"points": {"tube_tip": {"status": "ok", "xyz_m": tip,
                                        "axis_xyz": [0., 0., 1.], "silhouette_rms_px": [.5, .5]}}}

    def check_roi(image, *, holder, before_step, after_step):
        assert holder == "right"
        assert before_step == step - 1
        assert after_step == step
        events.append(("check_cap", holder))
        return {"status": cap_status}

    from pyrualean import robodojo_insert_slip as slip_detection

    monkeypatch.setattr(slip_detection, "check_cap_slip", check_roi)
    robot = SimpleNamespace(move_to=move, home=lambda **options: reached, image=lambda *_: None,
                            state=lambda: SimpleNamespace(arm=lambda holder: arm, step=step),
                            observe_insert_features=observe, measure_insert_features=measure)
    monkeypatch.setattr(control, "correction_pose", lambda *_: ((slot + [0., 0., .093 if cap_status else .105]).tolist(),
                                                               (0, 0, 0)))
    result = control.align_above_slot(robot, slot, holder="right",
                                      viewing_poses=[([0, 0, 1], 0, 0, 0), ([0, .1, 1], 0, 0, 0)],
                                      prefer_holder_wrist=cap_status is not None,
                                      verify_first_descent=cap_status is None,
                                      verify_cap_slip=cap_status is not None)

    assert result["status"] == status
    move_index = events.index(("move", "right"))
    if cap_status is None:
        assert holder_moves == 1
        if slip is not None:
            assert result["first_descent"]["tip_drift_m"] == pytest.approx(slip)
        assert events[move_index + 1:move_index + 3] == [("observe", "cam_left_wrist"), ("observe", "cam_right_wrist")]
    else:
        assert events[move_index + 1] == ("check_cap", "right")
        assert len(result["cap_slip_checks"]) == holder_moves
        assert holder_moves == (1 if cap_status == "slipped" else 2)
    assert (result["descent"] is not None) == (status == "ok")
