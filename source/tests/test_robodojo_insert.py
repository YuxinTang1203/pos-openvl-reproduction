"""Regression coverage for combining calibrated wrist captures across motion."""
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean.hosts.robodojo_insert import InsertObservations
from pyrualean.openvl_geometry import calibrated_view
from tests.test_phase_tools import metadata, pixels


def test_moved_wrist_can_reobserve_a_stationary_tube():
    holder = {"right_ee_pose": [.3, .1, .9, 1., 0., 0., 0.], "right_ee_joint_state": [.23]}
    steps = SimpleNamespace(index=lambda _: 2, records=[{"state": holder}] * 3)
    primitives = SimpleNamespace(env=SimpleNamespace(get_obs=lambda: {"state": holder}))
    insert = InsertObservations(primitives, steps)
    point = [.1, .05, -1.3]
    for step, camera_x in enumerate((-.2, .2)):
        insert.observations[step + 1] = {
            "view": calibrated_view(metadata(camera_x)), "camera": "cam_left_wrist",
            "step": step * 2, "holder": "right", "holder_state": insert.holder_state(holder, "right"),
            "hints": {"tube_tip": np.asarray(point)}, "pixels": {"tube_tip": pixels(point, camera_x)},
        }

    result = insert.measure([1, 2])
    assert result["status"] == "ok"
    np.testing.assert_allclose(result["points"]["tube_tip"]["xyz_m"], point)

    # The holder moved between the two views before returning to the original pose.
    steps.records[1] = {"state": {**holder, "right_ee_pose": [.31, .1, .9, 1., 0., 0., 0.]}}
    with pytest.raises(ValueError, match="Holding arm or gripper moved"):
        insert.measure([1, 2])
