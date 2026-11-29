#!/usr/bin/env python3
"""Paired fixed, preset and active wrist-view replay of a single tube insertion.

Run under RoboDojo's Isaac Sim Python with the local SAM3 service running.
Object poses are obtained by the scorer only, after commanding the approach.
"""
import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def make_environment(app, *, need_planner=True):
    from omegaconf import OmegaConf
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
        policy_name="paired_insert_geometry", additional_info="rgb_geometry", seed=0, eval_num=2,
    )
    config = {
        section: load_yaml(str(base / section / (name + ".yml")))
        for section, name in settings["config"].items()
    }
    config["sim"]["scene"]["num_envs"] = 1
    config["sim"]["seed"] = [0]
    if not need_planner:
        for robot in config["robot"]["robots"]:
            robot["need_planner"] = False
    config["camera"]["default_frequency"] = settings["observation"]["collect_freq"]
    config = OmegaConf.create({
        **config, "task_env": load_yaml("task/RoboDojo/config/insert_tubes.yml"),
        "eval_cfg": settings, "deploy_cfg": {"port": 1},
    })
    config, _ = process_config(process_randomization(config), task_name="insert_tubes")
    return eval_env.create_eval_env(config, app)


class Bridge:
    def __init__(self, env):
        self.env = env
        self.observation = None

    def get_obs(self):
        if self.observation is None:
            self.env.obs_manager.render_for_capture()
            self.observation = self.env.obs_manager.get_obs(env_idx_list=[0])[0]
        return self.observation

    def get_status(self):
        return {"step": self.env.take_action_cnt[0], "step_limit": self.env.step_lim}

    def step(self, action):
        self.env.take_action(action)
        self.observation = None
        return None, None, False, {"status": self.get_status()}


# Idle left wrist poses for the common right-arm staging pose.
VIEWING_POSES = (
    ([-0.095, -0.349, 1.001], -10.25, -41.59, 0),
    ([-0.074, -0.183, 0.961], -10.45, -75.79, 0),
    ([0.041, -0.286, 0.959], -9.06, -18.34, 0),
)
MODES = ("fixed", "preset", "active")


def run_episode(env, layout, mode, sam3, out):
    import numpy as np
    from pyrualean.hosts import robodojo_kinematics as kin, robodojo_tools as tools
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    env.reset(seed=[layout])
    # Score the single tube explicitly after physical release.
    env.is_episode_end = lambda: False
    bridge = Bridge(env)
    toolkit = NativeToolkit(bridge, sam3, out, colour_only=True)
    robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
    result = {"layout": layout, "variant": mode, "inserted": False,
              "view_steps": 0, "motions": [], "observations": []}

    def move(xyz, *, arm="right", pitch, yaw, roll=0, gripper=0):
        motion = robo.move_to(list(xyz), arm=arm, pitch=pitch, yaw=yaw, roll=roll,
                              gripper=gripper, path="auto")
        result["motions"].append({"arm": arm, "target": list(xyz), "reached": motion.reached,
                                  "final": motion.final_xyz, "ik_error": motion.ik_error,
                                  "blocked": motion.blocked, "path": motion.path})
        return motion.reached

    def stop(reason):
        result["stop_reason"] = reason
        result["native_steps"] = bridge.get_status()["step"]
        return result

    def pose(label):
        values = env.scene_manager.layout_manager.get_instance_pose(0, label=label)
        return [np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)
                .astype(float).reshape(-1) for v in values]

    label = {0: "tube2", 54: "tube1"}[layout]

    # Rack targeting and grasp are shared across all three groups.
    rack = robo.locate("blue plastic test tube rack")
    if not rack.found or rack.center_xyz is None:
        return stop("rack_coarse_localization")
    # The public nominal rack height is shared by both arms of the experiment.
    # Aim at the front-right region of the rack in both layouts and all variants.
    slot_hint = [float(rack.center_xyz[0]) + 0.071, .012, kin.TABLE_Z + .060]
    slot_head = robo.observe_insert_features("cam_head", slot_hint=slot_hint)
    result["observations"].append(slot_head)
    slot = slot_head["conditional_plane_xyz_m"].get("slot")
    if slot is None:
        return stop("head_slot_detection")
    coarse_slot = slot
    obs = bridge.get_obs()
    rgb = obs["vision"]["cam_head"]["color"]
    masks = sam3.segment_all(rgb, text_prompt="white tube with orange cap", min_score=0.3)
    if not masks:
        return stop("tube_detection")
    target = max(masks, key=lambda item: np.nonzero(item.mask)[1].mean())
    # Same RGB geometry as locate_candidate, using its already chosen mask.
    tube = tools._locate_mask_result(toolkit._primitives, obs, "cam_head", target.mask,
                                    text_prompt=None, score=target.score, min_score=.2)
    result["coarse_tube"] = tube
    if tube.get("center_xyz") is None:
        return stop("tube_coarse_localization")
    x, y, _ = tube["center_xyz"]
    gy = tube["grasp_yaw"]
    if not move([x, y, .86], pitch=90, yaw=gy, gripper=-1):
        return stop("pregrasp_motion")
    if not move([x, y, .782], pitch=90, yaw=gy, gripper=-1):
        return stop("grasp_motion")
    grip = robo.set_gripper("right", 1)
    result["grip_opening"] = grip.opening
    if not grip.holding:
        return stop("empty_grasp")
    if not move([x, y, .855], pitch=90, yaw=gy, gripper=1):
        return stop("lift")
    if not move([.12, -.105, .95], pitch=55, yaw=-40, gripper=1):
        return stop("staging")

    # Baseline models the narrow end 59 mm below the grasp along its z axis.
    # Measure that same offset in the held, tilted pose in all three groups.
    holder = robo.state().right
    stage_tcp = np.asarray(holder.tcp_pos)
    stage_rotation = kin.rot_from_quat(holder.eef_quat)
    local_tip = np.array([0., 0., -.059])
    hint = (stage_tcp + stage_rotation @ local_tip).tolist()
    tip_before, _ = pose(label)
    before_views = bridge.get_status()["step"]
    measurement = robo.measure_held_insert_tip(hint, holder="right", viewing_poses=VIEWING_POSES,
                                              mode=mode)
    result["view_steps"] = bridge.get_status()["step"] - before_views
    result["tip_measurement"] = measurement
    tip = measurement["xyz_m"]
    tip_after, _ = pose(label)
    result["staging"] = {
        "nominal_tip_error_mm": float(np.linalg.norm(np.asarray(hint) - tip_before) * 1000),
        "tip_displacement_during_wrist_motion_mm": float(np.linalg.norm(tip_after - tip_before) * 1000),
        "triangulated_tip_error_mm": None if tip is None else float(np.linalg.norm(tip - tip_before) * 1000),
    }
    if not measurement["home_reached"]:
        return stop("viewing_arm_not_home")
    result["tip_verified"] = tip is not None
    if tip is not None:
        local_tip = stage_rotation.T @ (np.asarray(tip) - stage_tcp)
    result["target_slot_xyz_m"] = slot
    result["predicted_local_tip_m"] = local_tip.tolist()
    # Separate bringing the tube upright from translating over the rack.
    if not move([.12, -.105, .95], pitch=0, yaw=0, gripper=1):
        return stop("upright_motion")
    final_rotation = kin.orientation(0, 0, 0)
    upright_state = robo.state().right
    upright_tip = pose(label)[0]
    upright_offset = kin.rot_from_quat(upright_state.eef_quat).T @ (
        upright_tip - upright_state.tcp_pos
    )
    staged_offset = stage_rotation.T @ (tip_after - stage_tcp)
    result["staging"]["tip_shift_in_gripper_after_upright_mm"] = float(
        np.linalg.norm(upright_offset - staged_offset) * 1000
    )
    delta = final_rotation @ local_tip
    tx, ty = np.asarray(slot)[:2] - delta[:2]
    hover = float(slot[2] + .020 - delta[2])
    if not move([tx, ty, .95], pitch=0, yaw=0, gripper=1):
        return stop("high_approach_motion")
    if not move([tx, ty, hover], pitch=0, yaw=0, gripper=1):
        return stop("preinsert_motion")

    # Record geometry immediately before descent, without using it for control.
    xyz, quat = pose(label)
    approach_state = robo.state().right
    approach_offset = kin.rot_from_quat(approach_state.eef_quat).T @ (xyz - approach_state.tcp_pos)
    result["staging"]["tip_shift_in_gripper_after_approach_mm"] = float(
        np.linalg.norm(approach_offset - upright_offset) * 1000
    )
    rack_xyz, rack_quat = pose("slot")
    rack_rot = kin.rot_from_quat(rack_quat)
    holes = np.array([[x, y, .03] for x in (-.072, -.036, 0., .036, .072)
                      for y in (-.018, .018)]) @ rack_rot.T + rack_xyz
    distances = np.linalg.norm(holes[:, :2] - np.asarray(coarse_slot)[:2], axis=1)
    truth = holes[np.argmin(distances)]
    result["slot_error_mm"] = float(np.linalg.norm(np.asarray(slot) - truth) * 1000)
    axis = kin.rot_from_quat(quat)[:, 1]
    result["preinsert"] = {
        "tip_xyz_m": xyz.tolist(), "hole_xyz_m": truth.tolist(),
        "lateral_error_mm": float(np.linalg.norm((xyz - truth)[:2]) * 1000),
        "axis_tilt_deg": float(np.rad2deg(np.arccos(np.clip(axis[2], -1, 1)))),
        "tip_height_over_rim_mm": float((xyz[2] - truth[2]) * 1000),
        "gripper_opening": approach_state.gripper,
    }
    # Same commanded depths relative to the chosen opening in all three groups.
    for below in (.005, .013):
        if not move([tx, ty, float(slot[2] - below - delta[2])], pitch=0, yaw=0, gripper=1):
            break
    robo.set_gripper("right", -1)
    move([tx, ty, .955], pitch=0, yaw=0, gripper=-1)
    for _ in range(160):
        env.sim_step(render=False)
    checks = [bool(env.reward_manager.check_once(item, 0)) for item in env._tube_checks(int(label[-1]))]
    result["official_single_tube_checks"] = dict(zip(("depth", "in_rack", "upright"), checks))
    result["inserted"] = all(checks)
    result["released_tip_xyz_m"] = pose(label)[0].tolist()
    return stop("completed")


def main():
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sam3", default="http://127.0.0.1:47821")
    parser.add_argument("--layouts", type=int, nargs="+", choices=(0, 54), default=[0, 54])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    add_zero_delay_kit_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    try:
        from pyrualean.hosts.sam3_service import RemoteSam3

        sam3 = RemoteSam3(args.sam3, timeout_s=30)
        env = make_environment(app)
        results = []
        try:
            for layout in args.layouts:
                for mode in args.modes:
                    print(f"Starting layout {layout}, mode={mode}", flush=True)
                    trial = args.out / f"layout-{layout}-{mode}"
                    result = run_episode(env, layout, mode, sam3, trial)
                    results.append(result)
                    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
                    print(f"Trial outcome: {result['stop_reason']} inserted={result['inserted']} "
                          f"view_steps={result['view_steps']}", flush=True)
        finally:
            env.close()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
