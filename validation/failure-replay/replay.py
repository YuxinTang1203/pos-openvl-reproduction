"""Execute archived native actions with an optional state observation at one branch."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "logs/robodojo-fusion-20261114/completed"
sys.path.insert(0, str(ROOT / "validation/insert-tubes-triangulation"))


def make_environment(app, task, *, need_planner=True, eval_seed=0):
    from omegaconf import OmegaConf
    from src.eval_client import eval_env
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    class NoPolicy:
        def __init__(self, **_):
            pass

        def call(self, *, func_name):
            if func_name != "reset":
                raise ValueError(f"Unexpected model call: {func_name}")

    eval_env.WsModelClient = NoPolicy
    base = Path("env_cfg")
    settings = load_yaml(str(base / "arx_x5.yml"))
    settings.update(task_name=task, num_envs=1, device_id=0, eval_batch=False,
                    policy_name="failure_replay", additional_info="local", seed=eval_seed, eval_num=1)
    config = {
        section: load_yaml(str(base / section / f"{name}.yml"))
        for section, name in settings["config"].items()
    }
    config["sim"]["scene"]["num_envs"] = 1
    config["sim"]["seed"] = [0]
    if not need_planner:
        for robot in config["robot"]["robots"]:
            robot["need_planner"] = False
    config["camera"]["default_frequency"] = settings["observation"]["collect_freq"]
    config = OmegaConf.create({
        **config, "task_env": load_yaml(f"task/RoboDojo/config/{task}.yml"),
        "eval_cfg": settings, "deploy_cfg": {"port": 1},
    })
    config, _ = process_config(process_randomization(config), task_name=task)
    return eval_env.create_eval_env(config, app)


def plain(value):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float).reshape(-1)


def pose(env, label):
    manager = env.scene_manager.layout_manager
    return [plain(value) for value in manager.get_instance_pose(0, label=label)]


def score(env):
    reward = env.reward_manager
    success = bool(reward.get_reward(final_check=True)[0] >= .999)
    points = 100 if success else (float(reward.get_score()[0]) if hasattr(env, "get_score") else 0)
    return {"official_success_predicate": success, "official_score_0_100": points,
            "native_steps": int(env.take_action_cnt[0])}


class Motion:
    def __init__(self, env):
        from compare_insert import Bridge
        from pyrualean.hosts import robodojo_tools as tools
        from pyrualean.hosts.robodojo_native import _Primitives

        self.bridge = Bridge(env)
        self.tools = tools
        self.primitives = _Primitives(self.bridge, None, True)
        observation = self.bridge.get_obs()
        self.primitives._last_obs = observation
        start = {arm: tools._joints(observation["state"], arm) for arm in tools.ARMS}
        self.commands = {
            "move_pose": partial(tools.move_pose, self.primitives, start),
            "grip": partial(tools.grip, self.primitives),
            "home": partial(tools.home, self.primitives, start),
        }

    def execute(self, name, params):
        before = self.bridge.get_status()["step"]
        result = self.commands[name](**params)
        fields = ("reached", "holding", "ik_error", "final_xyz", "dist_to_target_m",
                  "orientation_error_deg", "width_m", "opening", "error", "blocked")
        return {"tool": name, "input": params,
                "result": {key: result[key] for key in fields if key in result},
                "steps": int(self.bridge.get_status()["step"] - before)}

    def tcp(self, arm):
        from pyrualean.hosts import robodojo_kinematics as kin

        state = self.bridge.get_obs()["state"]
        transform = kin.fk(arm, self.tools._joints(state, arm))
        return kin.tcp(transform)


def state_at_release(env, motion):
    import numpy as np
    from pyrualean.hosts import robodojo_kinematics as kin

    tcp = motion.tcp("right")
    tubes = []
    for label in ("tube0", "tube1", "tube2"):
        tip, quat = pose(env, label)
        axis = kin.rot_from_quat(quat)[:, 1]
        closest = tip + axis * np.clip((tcp - tip) @ axis, 0, .11)
        tubes.append((float(np.linalg.norm(tcp - closest)), label, tip, axis))
    grasp_dist, label, tip, axis = min(tubes, key=lambda item: item[0])
    rack, quat = pose(env, "slot")
    rim = np.array([[x, y, .03] for x in (-.072, -.036, 0., .036, .072)
                    for y in (-.018, .018)]) @ kin.rot_from_quat(quat).T + rack
    hole = rim[np.argmin(np.linalg.norm((rim - tip)[:, :2], axis=1))]
    return {
        "tcp_xyz_m": tcp.tolist(), "tube": label, "tip_xyz_m": tip.tolist(),
        "axis": axis.tolist(), "distance_tcp_to_tube_m": grasp_dist,
        "hole_xyz_m": hole.tolist(), "correction_xy_m": (hole - tip)[:2].tolist(),
        "tip_above_rim_m": float(tip[2] - hole[2]),
    }


def settle_and_grade(env):
    for _ in range(160):
        env.sim_step(render=False)
    return score(env)


def held_item_checks(env, label):
    return [bool(env.reward_manager.check_once(check, 0)) for check in
            env._tube_checks(int(label[-1]))]


def archive_replay(env, episode, mode):
    import numpy as np

    folder = ARCHIVE / episode
    archived = json.loads((folder / "official_result.json").read_text())
    layout = next(iter(archived["details"].values()))["layout_id"]
    env.reset(seed=[layout])
    env.run_reward()
    env.get_score()
    motion = Motion(env)
    result = {"task": "insert_tubes", "episode": episode, "layout": layout,
              "mode": mode, "historical_score": archived["score"], "actions": []}
    with (folder / "calls.jsonl").open() as source:
        for line in source:
            call = json.loads(line)
            if not call["stateful"]:
                continue
            if env.end_flag[0]:
                break
            index = call["index"]
            if episode == "09-A-l54-r1" and index == 75:
                state = state_at_release(env, motion)
                result["pre_release"] = state
                if mode != "recorded_actions":
                    dx, dy = state["correction_xy_m"]
                    x, y, z = state["tcp_xyz_m"]
                    distance = float(np.hypot(dx, dy))
                    if .002 < distance <= .035 and state["distance_tcp_to_tube_m"] <= .05:
                        corrected = motion.execute("move_pose", {
                            "xyz": [x + dx, y + dy, z], "arm": "right", "gripper": 1, "path": "line",
                        })
                        result["oracle_action"] = corrected
                        result["after_correction"] = state_at_release(env, motion)
                        if mode == "oracle_xyz" and corrected["result"].get("reached"):
                            corrected_state = result["after_correction"]
                            height = corrected_state["tip_above_rim_m"]
                            if .004 < height <= .040 and corrected_state["axis"][2] >= .866:
                                xx, yy, zz = corrected_state["tcp_xyz_m"]
                                result["oracle_descent"] = motion.execute("move_pose", {
                                    "xyz": [xx, yy, zz - height - .004], "arm": "right",
                                    "gripper": 1, "path": "line",
                                })
                                result["before_modified_release"] = state_at_release(env, motion)
                    else:
                        result["oracle_action"] = {"skipped": "offset outside correction range or tube distant"}
            item = motion.execute(call["tool"], call["kwargs"])
            item["source_index"] = index
            item["historical_steps"] = call["env_steps"]
            recorded = call["summary"] or {}
            item["historical_result"] = {key: recorded[key] for key in ("reached", "holding", "final_xyz")
                                         if key in recorded}
            result["actions"].append(item)
            if episode == "09-A-l54-r1" and index == 76:
                result["first_tube_checks_after_retreat"] = held_item_checks(
                    env, result["pre_release"]["tube"]
                )
                result["first_tube_pose_after_retreat"] = pose(
                    env, result["pre_release"]["tube"]
                )[0].tolist()
    result["final_tube_checks"] = {f"tube{i}": held_item_checks(env, f"tube{i}") for i in range(3)}
    result["outcome"] = score(env)
    return result


def main():
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+",
                        default=["09-A-l54-r1", "12-A-l0-r1"])
    parser.add_argument("--insert-modes", nargs="+", default=["recorded_actions", "oracle_xy"],
                        choices=["recorded_actions", "oracle_xy", "oracle_xyz"])
    parser.add_argument("--task", default="insert_tubes",
                        choices=["insert_tubes", "general_pickup", "stack_blocks"])
    parser.add_argument("--pickup-lift-recovery", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.pickup_lift_recovery and args.task != "general_pickup":
        parser.error("--pickup-lift-recovery requires --task general_pickup")
    add_zero_delay_kit_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    try:
        env = make_environment(app, args.task)
        try:
            if args.task == "insert_tubes":
                for episode in args.episodes:
                    modes = args.insert_modes if episode == "09-A-l54-r1" else ["recorded_actions"]
                    for mode in modes:
                        run = archive_replay(env, episode, mode)
                        path = args.out / f"{episode}-{run['mode']}.json"
                        path.write_text(json.dumps(run, indent=2) + "\n")
                        print(f"REPLAY {path.name} {run['outcome']}", flush=True)
            else:
                from controlled import run_controls

                run_controls(env, args)
        finally:
            env.close()
    except Exception:
        traceback.print_exc()
        app.close()
        raise SystemExit(1)
    else:
        app.close()


if __name__ == "__main__":
    main()
