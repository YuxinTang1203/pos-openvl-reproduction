from types import SimpleNamespace
import numpy as np
import pytest

from pyrualean import contact_motion, precision_execution
from pyrualean.contact_face import fused_landing_xy


@pytest.mark.parametrize(
    "kind, observed, expected",
    [
        ("press", [0.104, 0.043, 0.85], [0.104, 0.043, 0.782]),
        ("press", [0.3, 0.043, 0.85], [0.1, 0.04, 0.782]),
        ("grasp", [0.104, 0.043, 0.85], [0.1, 0.04, 0.785]),
    ],
)
def test_only_bounded_surface_xy_reaches_motion(monkeypatch, kind, observed, expected):
    guard = precision_execution.PrecisionExecution.__new__(precision_execution.PrecisionExecution)
    point = [0.1, 0.04, 0.785]
    guard.references = [
        {"target": "selected", "step": 0, "views": 2, "xyz_m": point, "top_z_m": 0.80}
    ]
    guard.contact_execution, guard.legacy_feedback = True, False
    guard.robo = SimpleNamespace(
        state=lambda: SimpleNamespace(step=1, arm=lambda _: SimpleNamespace(gripper=0))
    )
    guard.collect = lambda *args: ([], "uncertain", None, [])
    guard.pending = {}
    guard.surfaces = SimpleNamespace(get=lambda ref: {"status": "measured", "xyz": observed})
    guard.observe_contact = lambda *args: None
    guard.motion_with_frames = lambda original, xyz, *args, **kwargs: SimpleNamespace(
        final_xyz=xyz, ik_error=None, steps_used=0, reached=True, blocked=False
    )
    guard.publish = lambda report: None
    guard.primitives = SimpleNamespace()
    monkeypatch.setattr(contact_motion, "feasible_params", lambda state, xyz, params: params)
    monkeypatch.setattr("pyrualean.multiview_lift.LiftEvidence.begin", lambda *args: None)
    result = guard.run(
        None, 1, np.array([0.1, 0.04, 0.782]), {"arm": "left", "gripper": 1}, operation=kind
    )
    assert np.allclose(result.final_xyz, expected)


def test_fusion_keeps_collinear_middle_and_requires_visible_face():
    assert np.allclose(fused_landing_xy([0, 0], [0.01, 0], [0.20, 0]), [0.01, 0], atol=0.00001)
    assert fused_landing_xy([0, 0], [0.01, 0], None) is None
