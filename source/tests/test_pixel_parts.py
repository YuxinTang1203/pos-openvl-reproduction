from types import SimpleNamespace

import pytest

from pyrualean.pixel_parts import PixelParts
from pyrualean.precision_execution import PrecisionExecution


@pytest.mark.parametrize("enabled", [False, True])
def test_policy_pixel_reaches_motion_and_receipt(monkeypatch, enabled):
    from dataclasses import dataclass
    from pyrualean import contact_motion

    @dataclass
    class Result:
        final_xyz: list
        ik_error: bool = False
        steps_used: int = 1
        blocked: bool = False
        reached: bool = True
        contact_result: object = None

    point = SimpleNamespace(
        surface="object", pixel=(100, 123), camera="cam_head", xyz=(0.1, 0.2, 0.80)
    )
    arm = SimpleNamespace(tcp_pos=[0.1, 0.2, 0.845], gripper=0.0)
    state = SimpleNamespace(step=2, truncated=False, arm=lambda _: arm)
    reports = []
    primitives = SimpleNamespace()
    robo = SimpleNamespace(
        state=lambda: state,
        back_project=lambda *a: point,
        move_to=lambda xyz, **kw: Result(xyz),
        home=lambda *a: None,
        set_gripper=lambda *a: None,
        _backend=SimpleNamespace(toolkit=SimpleNamespace(_primitives=primitives)),
    )
    phases = SimpleNamespace(event=lambda kind, **kw: reports.append((kind, kw)))
    guard = PrecisionExecution(
        SimpleNamespace(robo=robo),
        SimpleNamespace(phases=phases),
        contact_execution=True,
        surface_contact_xy=enabled,
    )
    guard.collect = lambda *a: ([], "uncertain", None, [])
    monkeypatch.setattr(contact_motion, "start_surface", lambda *a: None)
    if enabled:
        monkeypatch.setattr(
            guard.pixel_surfaces,
            "get",
            lambda ref: {"status": "measured", "xyz": [0.103, 0.2, 0.80]},
        )
    selected = robo.back_project(100, 123)
    assert selected is point
    robo.move_to([0.1, 0.2, 0.785], operation="press")
    evidence = reports[-1][1]
    assert evidence["pixel_association"] == "copied_xy"
    assert evidence["pixel_part"]["pixel_rc"] == [100, 123]
    assert evidence["commanded_xyz_m"] == [0.103 if enabled else 0.1, 0.2, 0.785]
    arm.tcp_pos = [0.1, 0.2, 0.785]
    receipt = robo.move_to([0.1, 0.2, 0.86]).contact_result
    assert receipt["pixel_part"] == evidence["pixel_part"]
    assert not guard.references and (guard.surfaces is not None) == enabled


def test_competing_pixels_need_explicit_origin():
    parts = PixelParts()

    def point(col, surface="object"):
        return SimpleNamespace(
            camera="cam_head", pixel=(10, col), xyz=(0.1, 0.2, 0.8), surface=surface
        )

    first, second = point(3), point(4)
    a = parts.record(first, 1)
    parts.record(second, 2)
    assert parts.resolve(first.xyz) == (None, "ambiguous")
    assert parts.resolve([0.11, 0.21, 0.78], first) == (a, "explicit")
    assert parts.resolve([0.11, 0.21, 0.78]) == (None, "unlinked")
    assert parts.record(point(7, "table"), 3) is None
    with pytest.raises(ValueError):
        parts.resolve(first.xyz, point(3))
