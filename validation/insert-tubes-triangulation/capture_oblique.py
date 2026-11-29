#!/usr/bin/env python3
"""Capture layout 0 at home and from planned oblique wrist views in RoboDojo.

Run from the RoboDojo checkout using its Isaac Sim Python environment and
PYTHONPATH containing the RoboDojo and XPolicyLab directories. No policy
server, learned perception, or depth is used.
"""
import argparse
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

# Targets planned with ARX-X5 public forward kinematics from the rough RGB
# locations. The scene's object poses are logged separately for scoring.
OBLIQUE = {
    "left": (0.794171, 1.931110, 0.182900, 1.317126, 1.479351, 0.429518),
    "right": (-1.280370, 2.063498, 0.948756, -1.669622, -1.323223, -2.794200),
}


def capture(app, out):
    import numpy as np
    from omegaconf import OmegaConf
    from PIL import Image

    from src.eval_client import eval_env
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    class NoPolicy:
        def __init__(self, **_):
            pass

        def call(self, *, func_name):
            if func_name != "reset":
                raise ValueError(f"Unexpected policy request {func_name}")

    eval_env.WsModelClient = NoPolicy
    base = Path("env_cfg")
    settings = load_yaml(str(base / "arx_x5.yml"))
    settings.update(
        task_name="insert_tubes", num_envs=1, device_id=0, eval_batch=False,
        policy_name="offline_oblique_capture", additional_info="rgb_geometry", seed=0, eval_num=1,
    )
    settings["observation"]["vision"].update(intrinsic_matrix=True, extrinsic_matrix=True)
    resolved = {
        section: load_yaml(str(base / section / (name + ".yml")))
        for section, name in settings["config"].items()
    }
    resolved["sim"]["scene"]["num_envs"] = 1
    resolved["sim"]["seed"] = [0]
    resolved["camera"]["default_frequency"] = settings["observation"]["collect_freq"]
    config = OmegaConf.create({
        **resolved,
        "task_env": load_yaml("task/RoboDojo/config/insert_tubes.yml"),
        "eval_cfg": settings,
        "deploy_cfg": {"port": 1},
    })
    config, _ = process_config(process_randomization(config), task_name="insert_tubes")
    env = eval_env.create_eval_env(config, app)
    try:
        env.reset(seed=[0])
        # This is an observation-only replay. Do not let the task evaluator
        # terminate the scripted camera trajectory on an intermediate step.
        env.is_episode_end = lambda: False

        def as_list(value):
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            return np.asarray(value).reshape(-1).tolist()

        def snapshot(tag, cameras):
            env.obs_manager.render_for_capture()
            obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
            raw_poses = {}
            for label in ("tube1", "tube2"):
                pos, quat = env.scene_manager.layout_manager.get_instance_pose(0, label=label)
                raw_poses[label] = {"position_m": as_list(pos), "quat_wxyz": as_list(quat)}
            frames = {}
            for camera in cameras:
                vision = obs["vision"][camera]
                rgb = np.asarray(vision["color"])[..., :3]
                filename = f"{tag}_{camera}.png"
                Image.fromarray(rgb).save(out / filename)
                frames[camera] = {
                    "image": filename,
                    "shape": list(rgb.shape[:2]),
                    "intrinsic_matrix": np.asarray(vision["intrinsic_matrix"]).tolist(),
                    "extrinsic_matrix": np.asarray(vision["extrinsic_matrix"]).tolist(),
                }
            print("Captured", tag, "at native step", env.take_action_cnt[0], flush=True)
            return {
                "step": env.take_action_cnt[0],
                "cameras": frames,
                "robot_state": {name: as_list(value) for name, value in obs["state"].items()},
                "offline_ground_truth": raw_poses,
            }

        home = snapshot("home", ("cam_head", "cam_left_wrist", "cam_right_wrist"))
        initial_q = {
            arm: np.asarray(home["robot_state"][f"{arm}_arm_joint_state"])[:6]
            for arm in OBLIQUE
        }

        def move(arm, start, goal):
            for fraction in np.r_[np.linspace(0, 1, 32)[1:], np.ones(8)]:
                joints = {**initial_q, arm: start + fraction * (goal - start)}
                env.take_action({
                    **{f"{key}_arm_joint_state": value.tolist() for key, value in joints.items()},
                    "left_ee_joint_state": [1.0],
                    "right_ee_joint_state": [1.0],
                })

        captures = {"home": home}
        for arm, goal in OBLIQUE.items():
            goal = np.asarray(goal)
            move(arm, initial_q[arm], goal)
            captures[arm] = snapshot(f"oblique_{arm}", (f"cam_{arm}_wrist",))
            measured = np.asarray(captures[arm]["robot_state"][f"{arm}_arm_joint_state"])
            if np.max(np.abs(measured[:6] - goal)) > 0.1:
                raise RuntimeError(f"{arm} wrist did not reach its planned oblique view")
            (out / "capture.json").write_text(
                json.dumps({"layout": 0, "captures": captures}, indent=2) + "\n"
            )
            if arm == "left":
                move(arm, measured[:6], initial_q[arm])
    finally:
        env.close()


def main():
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    add_zero_delay_kit_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROBODOJO_RUN_ID", "offline-tube-oblique-geometry")
    launcher = AppLauncher(args)
    try:
        capture(launcher.app, args.out)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
