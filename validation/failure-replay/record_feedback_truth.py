"""Read-only recorder installed in an isolated RoboDojo evaluator for paired feedback trials."""
import json
from pathlib import Path


def values(array):
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    return array.reshape(-1).tolist()


def snapshot(env):
    manager = env.scene_manager.layout_manager
    labels = {"general_pickup": ["target"], "stack_blocks": ["block_0", "block_1", "block_2"],
              "insert_tubes": ["tube0", "tube1", "tube2", "slot"],
              "hang_mugs": ["mug0", "mug1", "mug2", "cup_holder"],
              "press_by_number": ["button0", "button1", "button2"]}[env.task_name]
    poses = {key: manager.get_instance_pose(0, label=key) for key in labels}
    positions = {key: values(value[0]) for key, value in poses.items()}
    ratios = {}
    if env.task_name == "press_by_number":
        for key in labels:
            name = manager.get_instance_name(0, label=key)
            meta = manager.get_instance_metadata(inst_name=name, env_idx=0)
            joint = meta["passive"]["functional"]["press"]["parent_joint"]
            if isinstance(joint, list):
                joint, = joint
            info = manager.get_scene_object(inst_name=name, env_idx=0).get_joint_info(joint)
            pos, low, high = (float(info[k]) for k in ("position", "lower", "upper"))
            ratios[key] = (pos - low) / (high - low)
    joints = {robot.arm_name.split("_")[0]: values(env.robot_manager.get_joint(robot, [0])[0])
              for robot in env.robot_manager.robot_list if robot.type == "target"}
    row = dict(step=int(env.take_action_cnt[0]), positions=positions, ratios=ratios, joints=joints,
               orientations={key: values(value[1]) for key, value in poses.items()})
    if env.task_name == "insert_tubes":
        row["seated"] = {f"tube{i}": [bool(env.reward_manager.check_once(check,0))
                                     for check in env._tube_checks(i)] for i in range(3)}
    if env.task_name == "hang_mugs":
        row["hung"] = {f"mug{i}": [bool(env.reward_manager.check_once(check, 0))
                                   for check in env._mug_checks(f"mug{i}")] for i in range(3)}
        row["features"] = {}
        for label in labels:
            instance = manager.get_instance_name(0, label)
            kind, tag = ("passive", "handle_support_point") if label == "cup_holder" else ("active", "handle")
            row["features"][label] = manager.get_functional_points(
                tag, kind, config=manager.get_instance_metadata(0, inst_name=instance),
                obj_name=instance, env_idx=0)
    # Local evaluator file only. This object is never added to an observation or returned by RPC.
    with Path("native-feedback-truth.jsonl").open("a") as output:
        output.write(json.dumps(row) + "\n")


def prepare(episode, source):
    import shutil
    dest = episode / "bench/src"
    shutil.copytree(source / "src", dest, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    file = dest / "eval_client/eval_env.py"
    content = file.read_text()
    anchor = "            self.take_action_batch([action], env_idx_list=[0])"
    assert content.count(anchor) == 1
    file.write_text(content.replace(anchor, """            from src.eval_client.record_feedback_truth import snapshot
            before = self.take_action_cnt[0]
            if before == 0:
                snapshot(self)
""" + anchor + """
            if self.take_action_cnt[0] != before:
                snapshot(self)"""))
    shutil.copy2(__file__, file.parent / Path(__file__).name)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("episode", type=Path, nargs="+")
    cli.add_argument("--source", type=Path, required=True)
    args = cli.parse_args()
    for episode in args.episode:
        prepare(episode, args.source)
