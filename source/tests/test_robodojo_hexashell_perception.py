import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from pycocotools import mask as coco

pytest.importorskip("hexashell")

from hexashell.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE
from hexashell.vision.sam3_client import Segment
from pyrualean.arms import ArmToolkit
from pyrualean.hosts import hexashell_perception
from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
from pyrualean.migrations import configure_migration
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot, object_sight_from_payload


def test_fusion_uses_upstream_mask_geometry_and_camera_history(tmp_path, monkeypatch):
    camera = Camera("head", HEAD_FOCAL, HEAD_POSE)
    corners = [(x, y, z) for x in (0.03, 0.08) for y in (0.0, 0.04) for z in (0.765, 0.805)]
    outline = cv2.convexHull(np.rint(camera.project(corners)[0]).astype(np.int32))
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(mask, outline, 1)
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[mask != 0] = (200, 40, 40)

    class Sam:
        def __init__(self, _url):
            pass

        def health(self):
            return {"ok": True}

        def close(self):
            pass

        def segment(self, image, **prompt):
            if not np.array_equal(image, rgb):
                return []
            rows, cols = np.nonzero(mask)
            return [Segment(mask.astype(bool), 0.9,
                            (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())), len(rows))]

    monkeypatch.setattr(hexashell_perception, "Sam3Client", Sam)
    state = {}
    for side, x in (("left", -0.30), ("right", 0.30)):
        state[f"{side}_arm_joint_state"] = [0.0] * 6
        state[f"{side}_ee_joint_state"] = [1.0]
        state[f"{side}_ee_pose"] = [x, -0.20, 0.92, 1.0, 0.0, 0.0, 0.0]

    class Env:
        step = 0

        def get_obs(self):
            return {"state": state, "vision": {"cam_head": {"color": rgb}}}

        def get_status(self):
            return {"step": self.step, "step_limit": 100}

    env = Env()
    native = NativeToolkit(env, None, tmp_path, colour_only=True, hexashell_sam3_url="http://mock")
    robot = RobodojoOfficialColourRobot(NativeBackend(native))
    kit = ArmToolkit(robot, arm="cells", workspace=tmp_path / "workspace", images="on-demand")
    config_path = Path(__file__).resolve().parents[1] / "integrations/migrations/general_harness/ablation_fusion.json"
    config = json.loads(config_path.read_text())
    config["openvl"]["config"] = str((config_path.parent / config["openvl"]["config"]).resolve())
    try:
        result = configure_migration(kit, config, task="Pick up the red block.", initial_images={})
        assert result["adaptation"]["perception_backend"] == "upstream_hexashell"
        assert result["adaptation"]["sam3_grasp"]["short_lift_m"] == .03
        assert result["native"]["segmentation_backend"] == "upstream_hexashell_sam3"
        assert kit.evidence_adapter.tools["Visual_Grounding_Tool"].client.segmenter is native.hexashell_perception.segmenter
        assert robot.camera_meta()["intrinsic_matrix"] == camera.matrix().tolist()
        encoded = coco.encode(np.asfortranarray(mask))
        seen = robot._readonly("locate_mask", dict(camera="cam_head", score=0.9, source_step=0,
                                mask_rle=encoded, source_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
        assert seen["geometry_source"] == "hexashell"
        assert seen["found"] and seen["instance_id"] and seen["views"] == 1
        assert kit._globals["hexashell_remeasure"](seen["instance_id"])["instance_id"] == seen["instance_id"]
        winner = native.hexashell_perception.view_pose(seen["instance_id"])
        assert "arm" in winner, winner
        grasp = robot.grasp_instance(seen["instance_id"], arm="left")
        assert grasp["status"] == "needs_observation" and not grasp["closed"]
        assert grasp["measurement"]["wrist_view"] == winner
        assert robot.grasp_instance(object_sight_from_payload(seen, "cam_head"), arm="left") == grasp
        assert "instance_id" in robot.grasp_instance("-0.04,-0.03", arm="left")["reason"]
        assert env.step == 0

        def move_pose(**pose):
            assert pose == {**winner, "allow_half_turn": False}
            env.step = 1
            return {"reached": True, "target_xyz": pose["xyz"], "steps_used": 1}

        monkeypatch.setitem(native._tools, "move_pose", move_pose)
        reobserved = kit._globals["hexashell_reobserve"](seen["instance_id"])
        assert reobserved["move"].reached and reobserved["measurement"]["source_step"] == 1
        assert reobserved["measurement"]["instance_id"] == seen["instance_id"]
        assert robot.camera_meta(step=0) == robot.camera_meta(step=1)
        before = env.get_obs()
        env.step = 2
        assert native.hexashell_perception.view_pose(seen["instance_id"]).get("error")
        after = {**before, "vision": {"cam_head": {"color": np.zeros_like(rgb)}}}
        native._primitives._last_obs = after
        assert not native.hexashell_perception.lift_observation(after, "cam_head", "block")[1]
        assert len(native.hexashell_perception.lift_observation(before, "cam_head", "block")[1]) == 1
        assert not native.hexashell_perception.lift_observation(after, "cam_head", "block")[1]
    finally:
        native.close()
