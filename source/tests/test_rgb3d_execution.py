import cv2
import numpy as np

from pyrualean.rgb3d_execution import tracked_shift
from pyrualean.hosts.robodojo_sight import head_view


def test_tracked_points_report_world_shift_and_reject_occlusion():
    rng = np.random.default_rng(7)
    image = np.zeros((480, 640), np.uint8)
    image[220:280, 290:350] = rng.integers(0, 256, (60, 60), dtype=np.uint8)
    mask = np.zeros_like(image)
    mask[225:275, 295:345] = 1
    features = cv2.goodFeaturesToTrack(image, 32, .01, 4, mask=mask)
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 5], [0, 1, -4]]), (640, 480))

    z = .82
    reference, _ = head_view().on_plane(np.array([250]), np.array([320]), z)
    moved, _ = head_view().on_plane(np.array([246]), np.array([325]), z)
    np.testing.assert_allclose(tracked_shift(image, shifted, features, z),
                               (moved-reference)[0], atol=.001)
    assert tracked_shift(image, np.zeros_like(image), features, z) is None
