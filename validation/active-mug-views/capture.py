"""Capture a paired perception probe in the official hang_mugs layout 0."""
import argparse
import json
import os
from pathlib import Path
from isaaclab.app import AppLauncher

def capture(app, out, handle_view=False, layout=0, stage=None, task="hang_mugs"):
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
        task_name=task, num_envs=1, device_id=0, eval_batch=False,
        policy_name="active_mug_capture", additional_info="rgb_geometry", seed=0, eval_num=1,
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
        "task_env": load_yaml(f"task/RoboDojo/config/{task}.yml"),
        "eval_cfg": settings,
        "deploy_cfg": {"port": 1},
    })
    config, _ = process_config(process_randomization(config), task_name=task)
    env = eval_env.create_eval_env(config, app)
    try:
        env.reset(seed=[layout])
        if stage and Path(env.seed_manager.seed_info[layout]["scene_layout"]).stem != f"{task}_{layout}":
            raise ValueError("Unexpected layout file")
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
            labels = {"hang_mugs": ("mug0", "mug1", "mug2"),
                      "pour_liquid_into_cup": ("cup",),
                      "press_by_number": ("button0", "button1", "button2")}
            for label in labels[task]:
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

        import subprocess
        from views import plan
        cams = ("cam_head", "cam_right_wrist")
        home = snapshot(f"{stage}-reset" if stage in ("handle", "object", "locked", "retry") else "home", cams)
        initial = {arm: np.asarray(home["robot_state"][f"{arm}_arm_joint_state"])[:6] for arm in ("left","right")}
        def move(start, end):
            for f in np.r_[np.linspace(0, 1, 32)[1:], np.ones(8)]:
                env.take_action({"left_arm_joint_state": initial["left"].tolist(),
                                 "right_arm_joint_state": (start+f*(end-start)).tolist(),
                                 "left_ee_joint_state":[1.], "right_ee_joint_state":[1.]})
        if stage:
            from heldout import acquire
            acquire(stage, layout, out, home, initial, move, snapshot, env)
            return
        replay = Path(__file__).resolve().parents[2] / "outputs/formal-part-grounding/hang_mugs/layout0-perception-replay.json"
        prior = json.loads(replay.read_text())
        archive = Path(__file__).resolve().parents[2] / prior["frame_directory"]
        images = [np.array(Image.open(out / home["cameras"][c]["image"])) for c in cams]
        # Reuse previous fixed-frame predictions only if the rerender matches.
        for c, im in zip(cams, images):
            diff = np.abs(im.astype(float)-np.array(Image.open(archive / (c+".png"))))
            if diff.mean() > 3:
                raise RuntimeError(f"Fixed frame changed ({c}, MAD {diff.mean()})")
        metas = [home["cameras"][c] for c in cams]
        if handle_view:
            from handle_view import collect
            collect(out, home, initial, move, snapshot, env)
            return
        report = {"layout": 0, "home":home, "targets":[]}
        for i, pred in enumerate(prior["predictions"]):
            worker = Path(__file__).with_name("views.py")
            payload = dict(metas=metas, files=[str(out / m["image"]) for m in metas],
                           centers=pred["centers_rc"], parts=pred["handles_rc"])
            result = json.loads(subprocess.check_output(
                [str(replay.parents[3] / ".venv/bin/python"), str(worker)],
                input=json.dumps(payload), text=True, env={**os.environ, "PYTHONPATH":str(replay.parents[3] / "source/src")}))
            row = {"query":pred["query"], "fixed":result, "steps":0}
            if result.get("xyz_m") is None:
                goal = plan(metas[0], pred["centers_rc"][0], initial["right"])
                before = int(env.take_action_cnt[0])
                move(initial["right"], goal)
                shot = snapshot(f"target{i}", cams)
                wrist = np.asarray(shot["cameras"][cams[1]]["extrinsic_matrix"])
                if np.allclose(wrist, metas[1]["extrinsic_matrix"], atol=.002):
                    raise RuntimeError("Wrist pose unchanged after commanded motion")
                row.update(active_capture=shot, steps=int(shot["step"])-before)
                measured = np.asarray(shot["robot_state"]["right_arm_joint_state"])[:6]
                move(measured, initial["right"])
            report["targets"].append(row)
            (out/"capture.json").write_text(json.dumps(report, indent=2))
    finally:
        env.close()


def main():
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--handle-view", action="store_true")
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--task", choices=("hang_mugs","pour_liquid_into_cup","press_by_number"), default="hang_mugs")
    parser.add_argument("--stage", choices=("home", "object", "handle", "locked", "retry"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    add_zero_delay_kit_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROBODOJO_RUN_ID", "offline-mug-active-geometry")
    launcher = AppLauncher(args)
    try:
        capture(launcher.app, args.out, args.handle_view, args.layout, args.stage, args.task)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
