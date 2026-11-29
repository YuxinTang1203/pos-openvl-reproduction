"""Regressions for physical evidence validity and its real fusion handoff."""

import json

import numpy as np
import pytest

from pyrualean._backend import Ledger
from pyrualean.arms import ArmToolkit
from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
from pyrualean.migrations import configure_migration
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.outcome_verification import OutcomeVerification
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from tests.test_openvl_locate_candidate import CONFIG, colour
from tests.test_phase_tools import metadata


class PublicMeasurements:
    def __init__(self):
        self.snapshots = {}

    def stamp(self):
        return self.revision

    def event(self, *_, **__):
        pass

    def check_snapshot(self, sample, cameras):
        assert self.snapshots[sample]["stamp"] == self.revision

    def measure_points(self, key, points):
        from pyrualean.phase_geometry import triangulate_point

        return {"snapshot_id": key, "points": {
            name: triangulate_point([calibrated_view(metadata(offset)) for offset in (-.2, .2)],
                                    pixels)
            for name, pixels in points.items()
        }, "sources": {"cam_head": {}, "cam_right_wrist": {}}}


def sample(helper, hand, opening, **points):
    phases = helper.phases
    ledger = helper.robo._ledger
    record = ledger.open("move_pose", {}, stateful=True)
    step = ledger.stateful_calls()
    record.ok = True
    phases.revision = (step, step)
    key = str(step)
    phases.snapshots[key] = {
        "stamp": phases.revision,
        "summary": {"state": {"right": {"tcp_pos": hand,
                                        "eef_quat": [1, 0, 0, 0], "gripper": opening}}},
    }
    matches = {}
    for name, point in points.items():
        matches[name] = []
        for x in (-.2, .2):
            row, col, _ = calibrated_view(metadata(x)).project(np.array(point))
            matches[name].append([row, col])
    return helper.sample_outcome(key, matches)["sample_id"]


@pytest.fixture
def helper():
    from types import SimpleNamespace

    return OutcomeVerification(SimpleNamespace(robo=SimpleNamespace(_ledger=Ledger())),
                               PublicMeasurements())


@pytest.mark.parametrize("z,status", [(-.64, "consistent"), (-.8, "contradicted"), (-.7, "unknown")])
def test_lift_checks_actual_object_and_keeps_uncertainty(helper, z, status):
    before = sample(helper, [0, 0, -.8], .23, target=[0, 0, -.8])
    after = sample(helper, [0, 0, -.64], .23, target=[0, 0, z])
    result = helper.verify_lift(before, after, arm="right", min_lift_m=.1, max_slip_m=.07)
    assert result["status"] == status
    assert helper.robo._ledger.records[-1].summary["status"] == status
    result["checks"].clear()
    assert helper.handoff()[0]["checks"]
    assert helper.handoff()[0]["current_for_action_revision"]
    sample(helper, [0, 0, -.6], .23)
    assert not helper.handoff()[0]["current_for_action_revision"]
    with pytest.raises(ValueError, match="stale"):
        helper.verify_lift(before, after, arm="right", min_lift_m=.1)


def test_stationary_gripper_and_target_do_not_establish_coupled_motion(helper):
    before = sample(helper, [0, 0, -.8], .23, target=[0, 0, -.8])
    after = sample(helper, [0, 0, -.8], .23, target=[0, 0, -.8])
    check = helper.verify_lift(before, after, arm="right", min_lift_m=.1)
    assert check["checks"] == {"target_height": "contradicted", "moves_with_gripper": "unknown"}


@pytest.mark.parametrize(("target", "hand", "status"), [
    ([0, 0, -.80], [0, 0, -.70], "consistent"),
    ([.05, 0, -.84], [0, 0, -.7], "contradicted"),
    ([0, 0, -.8], [0, 0, -.80], "unknown"),
])
def test_placement_requires_object_stability_and_withdrawal(helper, target, hand, status):
    released = sample(helper, [0, 0, -.80], 1., contact=[0, 0, -.80])
    retreated = sample(helper, hand, 1., contact=target, support=[0, 0, -.802])
    result = helper.verify_placement(released, retreated, arm="right",
                                     max_contact_gap_m=.025, max_drift_m=.025)
    assert result["status"] == status


def test_insert_replay_like_geometry_and_occlusion(helper):
    rim = [0, 0, -.825]
    failed = sample(helper, [0, 0, -.82], .24, rim=rim, tip=[.016, 0, -.794],
                    axis_point=[-.023, 0, -.694])
    result = helper.verify_insert(failed, max_lateral_m=.006, min_depth_m=.01, max_tilt_deg=10)
    assert result["status"] == "contradicted"
    assert result["checks"]["depth"] == "contradicted"
    np.testing.assert_allclose(result["measurements"]["depth_below_rim_m"], -.031)
    hidden = sample(helper, [0, 0, -.82], .24, rim=rim)
    assert helper.verify_insert(hidden, max_lateral_m=.006, min_depth_m=.01,
                                max_tilt_deg=10)["status"] == "unknown"


def test_landmark_move_uses_current_measurement_and_never_moves_on_unknown(helper):
    calls = []

    def move_and_observe(destination, **kwargs):
        calls.append((destination, kwargs))
        final = [destination[0] + .045, *destination[1:]]
        return {"status": "observed", "motion": {"reached": True, "final_xyz": final},
                "observation": {"step": 2}}

    helper.phases.move_and_observe = move_and_observe
    sid = sample(helper, [0, 0, -.72], 1., handle=[.018, .028, -.8])
    args = {"offset_xyz_m": [0., 0., .03], "arm": "right", "pitch": 90.}
    assert helper.move_to_landmark(sid, "handle", tolerance_m=.0001, **args)["status"] == "not_executed"
    assert helper.move_to_landmark(sid, "occluded", tolerance_m=.02, **args)["status"] == "not_executed"
    result = helper.move_to_landmark(sid, "handle", tolerance_m=.02, **args)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0][0], [.018, .028, -.77])
    assert result["observation"]["step"] == 2
    assert result["precision_status"] == "contradicted"
    assert calls[0][1]["cameras"] == ["cam_head", "cam_right_wrist"]
    requirement = {"moving": "handle", "reference": "occluded", "expected_delta_xyz_m": [0., 0., 0.],
                   "tolerance_xyz_m": [.01, .01, None]}
    blocked = helper.move_to_landmark(sid, "handle", tolerance_m=.02, require_relation=requirement, **args)
    assert blocked["status"] == "not_executed"
    assert blocked["required_relation"]["status"] == "unknown"
    sample(helper, [0, 0, -.7], 1., handle=[.018, .028, -.8])
    with pytest.raises(ValueError, match="stale"):
        helper.move_to_landmark(sid, "handle", tolerance_m=.02, **args)
    assert len(calls) == 1


@pytest.mark.parametrize(("moving_x", "status"), [
    (0., "consistent"), (.012, "unknown"), (.045, "contradicted"),
])
def test_relation_checks_only_requested_axes(helper, moving_x, status):
    sid = sample(helper, [0, 0, -.72], .2,
                 nozzle=[moving_x, 0., -.7], rim=[0., 0., -.8])
    result = helper.verify_relation(sid, "nozzle", "rim",
                                    expected_delta_xyz_m=[0., 0., 0.],
                                    tolerance_xyz_m=[.012, .012, None])
    assert result["status"] == status
    assert set(result["checks"]) == {"x", "y"}
    assert result["measurements"]["delta_xyz_m"][2] == pytest.approx(.1)


def test_fusion_delivers_readonly_check_even_when_cell_does_not_print(tmp_path):
    scene = colour.Scene([colour.CUBE])
    toolkit = NativeToolkit(scene, colour.Segmenter(scene), tmp_path / "native", colour_only=True)
    robot = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
    kit = ArmToolkit(robot, arm="cells", workspace=tmp_path / "workspace",
                     images="on-demand", feedback="pure")
    configure_migration(kit, {"kind": "v17_ablation", "profile": "fusion",
                              "outcome_verification": True,
                              "openvl": {"enabled": True, "config": str(CONFIG)}},
                        task="Insert the tube", initial_images={})
    capture = kit.execute_tool("python", {
        "code": "s=observe_scene(cameras=['cam_head','cam_right_wrist'])",
    })
    assert len(capture.images) == 2
    verify = kit.execute_tool("python", {"code": """
m = sample_outcome(s['snapshot_id'], {'rim': {'cam_head': [215, 320]}})
report = verify_insert(m['sample_id'], max_lateral_m=.004, min_depth_m=.01, max_tilt_deg=5)
"""})
    assert "exception" not in verify.result
    summary = verify.result["composite_decision"]["physical_outcomes"][0]
    assert summary["status"] == "unknown" and summary["current_for_action_revision"]
    evidence = kit.general_harness.evidence
    registered = json.loads(evidence["obs-" + str(kit.general_harness.sequence)]["text"])
    assert "verify_insert" in json.dumps(registered)
    assert scene.step_count == 0
    preview = kit.execute_tool("python", {"code": """
p = preview_motion([10., 10., 10.], candidates=[{'arm': 'right', 'pitch': 90}])
print(p['candidates'][0]['status'])
"""})
    assert "exception" not in preview.result
    assert "unreachable" in json.dumps(preview.result)
    assert scene.step_count == 0
    motion = kit.execute_tool("python", {"code": "robo.set_gripper('right', robo.CLOSE)"})
    assert not motion.result["composite_decision"]["physical_outcomes"][0]["current_for_action_revision"]
    pending = kit.execute_tool("finish", {"status": "success", "summary": "claim without proof"})
    assert pending.result["completion_review_pending"]
