from types import SimpleNamespace

import numpy as np

from pyrualean.feature_alignment import feature_goal
from pyrualean.hosts import robodojo_kinematics as kin


def test_goal_preserves_local_feature_offset_when_changing_orientation():
    hand = SimpleNamespace(tcp_pos=[.10, -.05, .95], eef_quat=kin.quat_wxyz(kin.orientation(0, 0, 0)))
    held = np.array([.105, -.048, .891])
    destination = np.array([.10, -.05, .869])
    axis = np.array([.11, 0., 1.])
    xyz, angles = feature_goal(hand, held, destination, direction=[0, 0, 1], clearance=.02, held_axis=axis)
    original = kin.rot_from_quat(hand.eef_quat)
    commanded = kin.orientation(*angles)
    offset = original.T @ (held - hand.tcp_pos)
    np.testing.assert_allclose(xyz + commanded @ offset, destination + [0., 0., .02], atol=1e-8)
    np.testing.assert_allclose(commanded @ original.T @ (axis / np.linalg.norm(axis)), [0, 0, 1], atol=1e-8)
    assert feature_goal(hand, held, [1, 1, 1], direction=[0, 0, 1], clearance=.02) is None
