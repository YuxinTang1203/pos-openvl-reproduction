from types import SimpleNamespace

import cv2
import numpy as np

from pyrualean.contact_features import candidate_mating_poses, fit_opening, line_from_points, visible_rims
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts.robodojo_sight import View


def view(position):
    pose = np.eye(4)
    pose[:3, 3] = position
    return View([[290., 0, 320.], [0, 290., 240.], [0, 0, 1]], pose, (480, 640))


def test_recovers_metric_opening_and_mating_axis():
    views = [view([-.17, -.11, 1.19]), view([.06, -.25, 1.24]), view([.19, .17, 1.23])]
    center = np.array([.10, -.03, .94])
    normal = np.array([.36, 0., np.sqrt(1 - .36 ** 2)])
    a = np.array([0., 1., 0.])
    b = np.cross(normal, a)
    angle = np.linspace(0., 2 * np.pi, 64, endpoint=False)
    rim = center + .018 * (np.cos(angle)[:, None] * a + np.sin(angle)[:, None] * b)
    ends = np.array([center - .03 * normal, center])
    rims_rc, ends_rc = [], []
    for camera in views:
        r, c, _ = camera.project(rim)
        rims_rc.append(np.column_stack((r, c)))
        r, c, _ = camera.project(ends)
        ends_rc.append(np.column_stack((r, c)))
    opening = fit_opening(views, rims_rc, center + [.004, -.003, .006])
    peg = line_from_points(views, ends_rc)
    np.testing.assert_allclose(opening["center_xyz_m"], center, atol=.001)
    assert abs(np.dot(opening["axis"], normal)) > .99
    np.testing.assert_allclose(peg["axis"], normal, atol=.001)


def test_obscured_opening_is_rejected():
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 32, 1, -1)
    cv2.circle(mask, (50, 50), 9, 0, -1)
    occluder = np.zeros_like(mask, dtype=bool)
    assert len(visible_rims(mask, occluder, [50, 50])) == 1
    occluder[50, 50] = True
    assert visible_rims(mask, occluder, [50, 50]) == []


def test_mating_goals_move_the_opening_along_the_reference_axis():
    hand = SimpleNamespace(tcp_pos=[.10, -.15, .94], eef_quat=[1., 0., 0., 0.])
    held_point = np.array([.13, -.135, .955])
    held_axis = [0., 1., 0.]
    reference = np.array([.05, .02, .93])
    clearances = [.04, .005, -.02]
    poses = candidate_mating_poses(hand, held_point, held_axis, reference, [1., 0., 0.], clearances)[0]
    for pose, clearance in zip(poses, clearances, strict=True):
        point = pose[:3, 3] + pose[:3, :3] @ np.subtract(held_point, hand.tcp_pos)
        np.testing.assert_allclose(point, reference + [clearance, 0., 0.])
        np.testing.assert_allclose(pose[:3, :3] @ held_axis, [1., 0., 0.], atol=1e-7)
        assert kin.rotation_error(pose[:3, :3], np.eye(3)) <= 90.0001
