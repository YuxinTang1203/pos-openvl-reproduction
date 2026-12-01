"""DINOv2 consumes the selected mask and preserves visibility and freshness."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("openvlharness")

from pyrualean import part_grounding, phase_tools
from pyrualean.dinov2_cube import unknown


@pytest.mark.parametrize(
    ("fit", "moves", "head_mismatch", "expected"),
    [
        (unknown("top_center_unverified"), False, False, "top_center_unverified"),
        ({"status": "ok", "xyz_m": [.1, -.1, .795]}, True, False, "stale_observation"),
        ({"status": "ok", "xyz_m": [.1, -.1, .795]}, False, False, "accepted"),
        (None, False, True, "stale_observation"),
    ],
)
def test_cube_top_tool_uses_selected_mask_and_preserves_freshness(
    monkeypatch, tmp_path, fit, moves, head_mismatch, expected
):
    rgb = np.zeros((30, 36, 3), dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[7:23, 8:24] = True
    obs = {"vision": {"cam_head": {"color": rgb + head_mismatch},
                      "cam_right_wrist": {"color": rgb}}}
    status = {"step": 12}
    env = SimpleNamespace(get_obs=lambda: obs, get_status=lambda: status)

    def unexpected(*args, **kwargs):
        pytest.fail("Selected-candidate localization must not redetect text or measure a fallback point")

    def current_candidate(binding_id, candidate_number):
        assert (binding_id, candidate_number) == ("grounding-1", 2)
        return {"camera": "cam_head", "image_id": "head-12"}, {}, mask, rgb

    sam = SimpleNamespace(segment_all=unexpected)
    primitives = SimpleNamespace(env=env, sam3_client=sam)
    toolkit = SimpleNamespace(_primitives=primitives)
    robo = SimpleNamespace(_backend=SimpleNamespace(toolkit=toolkit))
    kit = SimpleNamespace(robo=robo, _globals={},
                          evidence_adapter=SimpleNamespace(_current_candidate=current_candidate))
    harness = SimpleNamespace(prompt=lambda: "", _log=lambda *args, **kwargs: None)

    def locate(self, views, frames, selected):
        assert not head_mismatch
        assert len(views) == len(frames) == 2 and selected is mask
        if moves:
            status["step"] += 1
        return fit

    monkeypatch.setattr(phase_tools, "supported", lambda robot: True)
    view = SimpleNamespace(shape=mask.shape)
    monkeypatch.setattr(part_grounding.tools, "_view", lambda *args: view)
    monkeypatch.setattr(part_grounding.Dinov2CubeLocator, "locate", locate)
    monkeypatch.setattr(part_grounding, "native_point", unexpected)
    part_grounding.install(kit, harness, dinov2_assets=tmp_path)
    result = robo.locate_candidate_part("grounding-1", 2, wrist="cam_right_wrist")
    assert result["stereo_status"] == expected
    assert result["source_step"] == 12
    assert result["source_image_id"] == "head-12"
    assert result["binding_id"] == "grounding-1" and result["candidate_number"] == 2
    assert result["xyz_m"] == (fit["xyz_m"] if expected == "accepted" else None)
    assert "locate_part" not in kit._globals
