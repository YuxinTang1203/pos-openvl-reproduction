import numpy as np
import pytest
import cv2

from pyrualean.hosts.robodojo_sight import View
from pyrualean.temporal_geometry import pose_from_tracks


def scene(planar=False):
    rng = np.random.default_rng(45)
    anchors = rng.uniform([-.04, -.04, .80], [.04, .04, .85], (32, 3))
    if planar:
        anchors[:, 2] = .82
    rotation = cv2.Rodrigues(np.array([.2, -.1, .3]))[0]
    center = anchors.mean(0)
    moved = (anchors-center) @ rotation.T + center + [.03, -.02, .06]
    pose = np.eye(4)
    pose[:3, 3] = [.08, .01, 1.3]
    pose[:3, :3] = cv2.Rodrigues(np.array([.04, -.08, .2]))[0]
    view = View([[500, 0, 320], [0, 500, 240], [0, 0, 1]], pose, (480, 640))
    r, c, _ = view.project(moved)
    return view, anchors, np.c_[r, c], moved


@pytest.mark.parametrize('planar', [False, True])
def test_moving_camera_and_object_recover_material_motion(planar):
    view, anchors, rc, expected = scene(planar)
    rc[:4] += [80, -60]  # wrong tracks must not determine the pose
    visible = np.ones(32, bool)
    visible[4:8] = False
    fit = pose_from_tracks(view, anchors, rc, visible)
    assert fit['status'] == 'ok', fit
    ids = fit['inlier_indices']
    assert all(i >= 8 for i in ids)
    np.testing.assert_allclose(fit['anchor_xyz_m'], expected[ids], atol=1e-4)
    assert not fit['usable_for_success']


def test_occluded_predictions_do_not_become_3d_observations():
    view, anchors, rc, _ = scene()
    visible = np.arange(len(rc)) < 5
    fit = pose_from_tracks(view, anchors, rc, visible)
    assert fit['status'] == 'unknown'
    assert 'anchor_xyz_m' not in fit


def test_collinear_points_have_insufficient_pose_information():
    view, anchors, rc, _ = scene()
    anchors[:, 1:] = [.0, .82]
    assert pose_from_tracks(view, anchors, rc, np.ones(32, bool))['reason'] == 'collinear_anchors'
