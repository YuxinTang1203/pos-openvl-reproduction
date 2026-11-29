"""Regression coverage for view selection and native wrist-motion accounting."""
from types import SimpleNamespace

import pytest

from pyrualean import robodojo_insert_views as views
from tests.test_phase_tools import metadata


POSES = (
    ([-0.10, -0.35, 1.00], -10, -40, 0),
    ([-0.08, -0.18, .96], -10, -75, 0),
    ([.04, -.28, .96], -9, -18, 0),
)


class Robot:
    def __init__(self, static_fit):
        self.static_fit = static_fit
        self.positions = []
        self.homed = []
        self.captures = 0

    def state(self):
        return SimpleNamespace(truncated=False, arm=lambda _: SimpleNamespace(
            eef_quat=[1, 0, 0, 0], tcp_pos=[-.30, -.2, .92]))

    def observe_insert_features(self, camera, *, tube_hint, holder):
        assert holder == "right"
        self.captures += 1
        visible = self.static_fit or camera == "cam_left_wrist" and bool(self.positions)
        return {"observation_id": self.captures, "pixels_rc": {"tube_tip": [240, 320]} if visible else {}}

    def camera_meta(self, camera):
        return metadata(0)

    def measure_insert_features(self, ids):
        return {"points": {"tube_tip": {
            "status": "ok", "xyz_m": [.1, .05, .9], "std_xyz_m": [.002] * 3,
        }}}

    def move_to(self, xyz, *, arm, **kwargs):
        assert arm == "left"
        self.positions.append(xyz)
        return SimpleNamespace(reached=True, steps_used=2, blocked=False, ik_error=None)

    def home(self, arm):
        self.homed.append(arm)
        return SimpleNamespace(reached=True, steps_used=3)


@pytest.mark.parametrize(("mode", "static_fit", "indices", "steps", "status"), [
    ("fixed", False, [], 0, "unknown"),
    ("active", True, [], 0, "ok"),
    ("active", False, [0, 2, 0], 9, "ok"),
    ("preset", False, [0, 1, 2, 0], 11, "ok"),
])
def test_wrist_views_only_move_when_required(monkeypatch, mode, static_fit, indices, steps, status):
    robo = Robot(static_fit)
    monkeypatch.setattr(views, "_view_score", lambda pose, *_: pose[0][0])

    result = views.measure_held_tip(robo, [.1, .05, .9], "right", POSES, mode=mode)

    assert robo.positions == [POSES[index][0] for index in indices]
    assert robo.homed == (["left"] if steps else [])
    assert result["view_steps"] == steps
    assert result["status"] == status
