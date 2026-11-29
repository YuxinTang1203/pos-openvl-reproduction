"""Paired first-grasp ablation in the RGB-only RoboDojo evaluator."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from pyrualean import sam3_grasp
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts import robodojo_tools as tools
from pyrualean.hosts.sam3_service import RemoteSam3

ROOT = Path(__file__).resolve().parents[1]
MODES = ("baseline", "bound", "wrist", "verified")
TASKS = ("general_pickup", "stack_blocks")


def decision(motion, task, query, bound):
    primitives = motion.primitives
    obs = tools._obs(primitives)
    step = motion.bridge.get_status()["step"]
    camera = "cam_head"
    pixels = obs["vision"][camera]["color"]
    # Both arms start from the same SAM output. In the baseline the motion
    # still asks the stock text API to localize, losing the explicit selection.
    candidates = primitives.sam3_client.segment_all(pixels, text_prompt=query, min_score=.2)
    if not candidates:
        return None, None, {"status": "no_candidate"}
    if task == "stack_blocks":
        nominated = min(candidates, key=lambda item: (np.median(np.nonzero(item.mask)[1]),
                                                      -item.score))
    else:
        nominated = max(candidates, key=lambda item: item.score)
    if bound:
        geometry = tools._locate_mask_result(
            primitives, obs, camera, nominated.mask, text_prompt=None,
            score=float(nominated.score), min_score=.2, rgb3d_localization=False,
        )
    else:
        geometry = tools.locate(primitives, query)
    summary = {"candidate_count": len(candidates), "candidate_box": nominated.box,
               "candidate_score": nominated.score, "geometry": geometry}
    if geometry.get("center_xyz") is None or geometry.get("top_z") is None:
        return None, None, {**summary, "status": "no_geometry"}
    target = sam3_grasp.bind(primitives, obs, camera, nominated.mask, query,
                             geometry["center_xyz"], geometry["top_z"], step) if bound else None
    from robot_plan import centered, plan

    shown = tools._shown(obs)
    joints = {arm: tools._joints(shown, arm) for arm in kin.ARMS}
    contact = np.array(geometry["center_xyz"])
    contact[2] = max(float(contact[2]), kin.TABLE_Z + .015)
    choice = plan(centered(contact, geometry.get("grasp_yaw") or 0.), joints,
                  approach_m=sam3_grasp.PREGRASP_M, lift_m=sam3_grasp.SHORT_LIFT_M)
    return choice, target, {**summary, "status": "planned" if choice else "no_reachable_grasp"}


def read_truth(env):
    """Simulator-only scoring. All rigid distractors are included."""
    manager = env.scene_manager.layout_manager
    records = manager.object_records_by_type["Rigid"].layout_records_by_env[0]
    positions = {}
    centers = {}
    for item in records:
        instance = item["inst_name"]
        label = item.get("label") or instance
        p, q = manager.get_instance_pose(0, inst_name=instance)
        p, q = p.detach().cpu().numpy().reshape(3), q.detach().cpu().numpy().reshape(4)
        positions[label] = p.tolist()
        if label.startswith("block_"):
            vertices = np.asarray(manager.get_instance_bbox_vertices(instance, 0))
            local_center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
            world = p + kin.rot_from_quat(q) @ local_center
            centers[label] = float(sight.head_view().project(world)[1])
    return positions, centers


def classify(before, after, intended, tcp_before, tcp_after, closed):
    carried = []
    if closed:
        tcp_delta = np.subtract(tcp_after, tcp_before)
        for label, xyz in after.items():
            delta = np.subtract(xyz, before[label])
            if (delta[2] >= .025 and np.linalg.norm(delta - tcp_delta) <= .022
                    and np.linalg.norm(np.subtract(xyz, tcp_after)) <= .11):
                carried.append(label)
    return {"attempted": closed, "first_grasp_success": carried == [intended],
            "wrong_grasp": any(label != intended for label in carried), "carried": carried}


def trial(env, task, layout, mode, sam):
    from replay import Motion

    start = time.monotonic()
    env.reset(seed=[layout])
    env.run_reward()
    motion = Motion(env)
    motion.primitives.sam3_client = sam
    obs = motion.bridge.get_obs()
    instruction = str(obs.get("instruction", ""))
    if task == "general_pickup":
        matched = re.search(r"pick up (.+?) by 10\s*cm", instruction, re.I)
        if not matched:
            raise ValueError(f"No public pickup query in {instruction!r}")
        query = matched[1]
    else:
        query = "block"
    initial, block_px = read_truth(env)
    intended = "target" if task == "general_pickup" else min(block_px, key=block_px.get)
    choice, target, perception = decision(motion, task, query, mode != "baseline")
    actions = []
    before, after, tcp_before, tcp_after = initial, initial, None, None
    report = {"status": perception["status"], "closed": False}
    if choice:
        arm = choice["arm"]
        pitch, yaw, roll = choice["angles"]

        def move(xyz, command, path):
            action = motion.execute("move_pose", dict(
                xyz=xyz.tolist(), arm=arm, gripper=command, path=path,
                pitch=pitch, yaw=yaw, roll=roll))
            actions.append(action)
            return bool(action["result"].get("reached"))

        def grip(command):
            nonlocal before
            if command == 1:
                before, _ = read_truth(env)
            action = motion.execute("grip", dict(arm=arm, gripper=command))
            actions.append(action)
            return bool(action["result"].get("holding"))

        def tcp():
            nonlocal tcp_before
            xyz = motion.tcp(arm).tolist()
            if tcp_before is None:
                tcp_before = xyz
            return xyz

        report = sam3_grasp.execute(motion.primitives, target, arm, choice["xyz"],
                                     choice["angles"], move, grip, tcp,
                                     wrist=mode in ("wrist", "verified"), verify=mode == "verified")
        tcp_after = motion.tcp(arm).tolist()
        after, _ = read_truth(env)
    score = classify(before, after, intended, tcp_before, tcp_after, report["closed"])
    return {"task": task, "layout": layout, "mode": mode, "instruction": instruction,
            "query": query, "intended": intended, "initial_truth": initial,
            "before_close_truth": before, "after_lift_truth": after,
            "tcp_before_lift": tcp_before, "tcp_after_lift": tcp_after,
            "perception": perception, "report": report, "actions": actions,
            "seconds": time.monotonic() - start, **score}


def summary(root, tasks=TASKS):
    result = {}
    for task in tasks:
        groups = []
        for folder in sorted(root.glob(f"{task}-*")):
            rows = {mode: json.loads((folder / f"{mode}.json").read_text())
                    for mode in MODES if (folder / f"{mode}.json").exists()}
            if rows:
                groups.append(rows)
        matched = []
        mismatched = []
        for rows in groups:
            if len(rows) != len(MODES):
                continue
            baseline = rows["baseline"]
            reference = baseline["initial_truth"]
            same = all(row["intended"] == baseline["intended"]
                       and row["initial_truth"].keys() == reference.keys()
                       and all(np.linalg.norm(np.subtract(row["initial_truth"][key], xyz)) <= .005
                               for key, xyz in reference.items()) for row in rows.values())
            if same:
                matched.append(rows)
            else:
                mismatched.append(baseline["layout"])
        variants = {}
        for mode in MODES:
            items = [rows[mode] for rows in matched]
            closures = sum(row["attempted"] for row in items)
            successes = sum(row["first_grasp_success"] for row in items)
            wrong = sum(row["wrong_grasp"] for row in items)
            variants[mode] = {
                "trials": len(items), "closures": closures, "no_closure": len(items) - closures,
                "first_grasp_successes": successes, "wrong_grasps": wrong,
                "first_grasp_rate": successes / len(items) if items else None,
                "wrong_grasp_rate": wrong / len(items) if items else None,
                "wrong_grasp_rate_per_closure": wrong / closures if closures else None,
                "verification_confirmed": sum(row["report"]["status"] == "confirmed" for row in items),
                "verification_false_confirmed": sum(row["report"]["status"] == "confirmed"
                                                    and not row["first_grasp_success"] for row in items),
                "verification_unconfirmed_successes": (
                    sum(row["report"]["status"] != "confirmed" and row["first_grasp_success"]
                        for row in items) if mode == "verified" else None
                ),
            }
            for metric in ("first_grasp_success", "wrong_grasp"):
                variants[mode][f"{metric}_vs_baseline"] = {
                    "gained": sum(rows[mode][metric] and not rows["baseline"][metric]
                                  for rows in matched),
                    "lost": sum(rows["baseline"][metric] and not rows[mode][metric]
                                for rows in matched),
                }
        result[task] = {"matched_layouts": [rows["baseline"]["layout"] for rows in matched],
                        "mismatched_layouts": mismatched, "layouts_with_any_result": len(groups),
                        "variants": variants}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    if "--score-only" in sys.argv:
        args = parser.parse_args()
        print(json.dumps(summary(args.out), indent=2))
        return
    sys.path.insert(0, str(ROOT / "failure-replay"))
    sys.path.insert(0, str(ROOT / "pretrained-transfer"))
    from replay import AppLauncher, make_environment

    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--layouts", type=int, nargs="+", default=[23, 41])
    parser.add_argument("--sam", default="http://127.0.0.1:47829")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    add_zero_delay_kit_args(args)
    app = AppLauncher(args).app
    try:
        env = make_environment(app, args.task, need_planner=False)
        try:
            sam = RemoteSam3(args.sam, timeout_s=90)
            for index, layout in enumerate(args.layouts):
                directory = args.out / f"{args.task}-{layout}"
                directory.mkdir(parents=True, exist_ok=True)
                ordered = MODES if index % 2 == 0 else MODES[::-1]
                for mode in ordered:
                    path = directory / f"{mode}.json"
                    if path.exists():
                        continue
                    row = trial(env, args.task, layout, mode, sam)
                    pending = path.with_suffix(".tmp")
                    pending.write_text(json.dumps(row, indent=2) + "\n")
                    pending.replace(path)
                    print(args.task, layout, mode, row["report"]["status"], row["carried"], flush=True)
        finally:
            env.close()
    finally:
        app.close()


if __name__ == "__main__":
    main()
