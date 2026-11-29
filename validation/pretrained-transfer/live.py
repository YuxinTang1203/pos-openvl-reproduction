"""Matched online skill trials. The controller sees its own new RGB capture and joint readings."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np
from archive import OUT, CAMERAS
from robot_plan import centered, plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "failure-replay"))
from replay import AppLauncher, Motion, make_environment, pose
from bottleneck import button_ratio
from pyrualean.hosts.robodojo_tools import locate, _shown
from pyrualean.hosts.robodojo_kinematics import TABLE_Z
from pyrualean.hosts.sam3_service import RemoteSam3


def decide(motion, folder, variant, operation, query, args, exclude_arm=None):
    obs = motion.bridge.get_obs()
    state = _shown(obs)
    joints = {
        side: list(state[side + "_arm_joint_state"]) for side in ("left", "right")
    }
    result = locate(motion.primitives, query, include_evidence=True)
    checked_views = ["cam_head"]
    if variant in ("views", "grconvnet_fit") and not result.get("center_xyz"):
        for camera in CAMERAS[1:]:
            checked_views.append(camera)
            result = locate(
                motion.primitives, query, camera=camera, include_evidence=True
            )
            if result.get("center_xyz"):
                break
    if not result.get("center_xyz"):
        return None, {
            "status": "no localization",
            "result": result,
            "checked_views": checked_views,
        }
    rle = result.pop("mask_rle")
    mask = (
        np.repeat(np.arange(len(rle["counts"])) % 2, rle["counts"])
        .reshape(rle["size"])
        .astype(bool)
    )
    rgb = np.stack([obs["vision"][cam]["color"][..., :3] for cam in CAMERAS])
    np.savez_compressed(
        folder / "input.npz",
        rgb=rgb,
        source_camera=CAMERAS.index(result["camera"]),
        mask=mask,
        left=joints["left"],
        right=joints["right"],
    )
    yaw = result.get("grasp_yaw") or 0
    xyz = list(result["center_xyz"])
    top = result["top_z"]
    info = {"original": result, "query": query, "checked_views": checked_views}
    if variant not in (
        "baseline",
        "withdraw",
        "recover",
        "views",
        "verified",
        "semantic",
    ):
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(args.models / "deps"),
                str(args.models / "map-anything-main"),
                str(OUT.parents[1] / "source/src"),
            ]
        )
        env.pop("PYTHONHOME", None)
        command = [
            str(OUT.parents[1] / ".venv/bin/python"),
            str(Path(__file__).with_name("live_infer.py")),
            str(folder / "input.npz"),
            str(folder / "model.json"),
            str(args.models),
            "contact" if variant == "anchored" else variant,
        ]
        reference = folder.parent / "baseline"
        cache = reference / "model-cache.json"
        cached = False
        if cache.exists():
            with (
                np.load(reference / "input.npz") as original,
                np.load(folder / "input.npz") as live,
            ):
                cached = all(
                    key in original and np.array_equal(original[key], live[key])
                    for key in live.files
                )
        if variant in ("ggcnn", "grconvnet") and cached:
            cached = variant in json.loads(cache.read_text())
        if variant == "grconvnet_fit":
            cached = False
        if variant == "table" and cached:
            cached = "table" in json.loads(cache.read_text())
        if cached:
            (folder / "model.json").write_bytes(cache.read_bytes())
        else:
            subprocess.run(command, env=env, check=True)
        info["exact_input_cache"] = cached
        inference = json.loads((folder / "model.json").read_text())
        info["inference"] = inference
        if "center" not in inference:
            return None, info
        if variant == "table":
            if "table" not in inference:
                return None, info
            inference = inference["table"]
        xyz = inference["center"]
        top = inference["top"]
    if variant == "grconvnet_fit":
        from pyrualean.hosts import robodojo_kinematics as kin

        center = np.asarray(result["center_xyz"])
        center[2] = max(TABLE_Z + 0.015, center[2])
        surface = np.asarray(inference.get("surface_offsets", []))
        if surface.size == 0:
            return plan(centered(center, yaw), joints), info
        surface = surface + np.r_[center[:2], result["top_z"]]
        original = plan(centered(center, yaw), joints)
        if original:
            from robot_plan import clear_open_fingers

            if clear_open_fingers(
                center, kin.orientation(*original["angles"]), surface
            ):
                return original, info
        candidates = []
        for item in inference.get("grconvnet") or []:
            offset = np.r_[item["offset"], 0.0]
            for pitch in (90, 78, 66, 54, 42):
                candidates.append(
                    dict(
                        xyz=center + offset,
                        rot=kin.orientation(pitch, item["yaw"], 0),
                        score=item["quality"],
                    )
                )
        return plan(candidates, joints, surface) or original, info
    if variant in ("ggcnn", "grconvnet"):
        proposal = inference.get(variant)
        if not proposal:
            return None, info
        xyz = list(result["center_xyz"])
        xyz[:2] = np.asarray(xyz[:2]) + proposal["offset"]
        yaw = proposal["yaw"]
    if variant == "anchored":
        # Preserve the calibrated target translation and learned contact offsets / rotations.
        delta = np.asarray(result["center_xyz"]) - np.asarray(inference["center"])
        poses = [
            dict(p, xyz=(np.asarray(p["xyz"]) + delta).tolist())
            for p in inference.get("poses", [])
        ]
        return plan(poses, joints), info
    if variant == "contact":
        return plan(inference["poses"], joints), info
    xyz = [
        *xyz[:2],
        float(top) - 0.015 if operation == "press" else max(TABLE_Z + 0.015, xyz[2]),
    ]
    available = {k: v for k, v in joints.items() if k != exclude_arm}
    return plan(centered(xyz, yaw), available), info


def execute(motion, choice, operation, perception, contact_aware=False):
    arm = choice["arm"]
    angles = choice["angles"]
    xyz = np.asarray(choice["xyz"])
    actions = []

    def move(pt, grip, path):
        r = motion.execute(
            "move_pose",
            dict(
                arm=arm,
                xyz=list(pt),
                pitch=angles[0],
                yaw=angles[1],
                roll=angles[2],
                gripper=grip,
                path=path,
            ),
        )
        actions.append(r)
        return r["result"].get("reached")

    def grip(g):
        actions.append(motion.execute("grip", dict(arm=arm, gripper=g)))

    g = 1 if operation == "press" else -1
    grip(g)
    if move(choice["pre"], g, "auto"):
        clip = None
        if contact_aware and operation == "grasp":
            from pyrualean.multiview_lift import LiftEvidence

            visible = perception["original"]
            clip = LiftEvidence.begin(
                motion.primitives, [*visible["center_xyz"][:2], visible["top_z"]]
            )
            if clip:
                motion.primitives.contact_frame = clip.append
        reached = move(xyz, g, "line")
        terminal = actions[-1]["result"]
        can_close = False
        if (
            contact_aware
            and operation == "grasp"
            and terminal.get("blocked")
            and not terminal.get("ik_error")
        ):
            from pyrualean.hosts import robodojo_kinematics as kin

            observed = perception["original"]
            tcp = np.asarray(terminal["final_xyz"])
            # Finger pads must vertically overlap the estimated object, and the TCP must
            # project inside the inscribed circle of its observed footprint.
            pad_tip = (
                tcp + (kin.TIP_OFFSET - kin.TCP_OFFSET) * kin.orientation(*angles)[:, 0]
            )
            inside = (
                np.linalg.norm(tcp[:2] - np.asarray(observed["center_xyz"])[:2])
                <= observed["width_m"] / 2
            )
            can_close = inside and pad_tip[2] <= observed["top_z"]
        if reached or can_close or (contact_aware and operation == "press"):
            if operation == "grasp":
                grip(1)
            start = motion.tcp(arm)
            start_step = motion.bridge.get_status()["step"]
            move(xyz + [0, 0, 0.12], 1, "auto")
            if clip:
                if motion.capture_folder:
                    end_step = motion.bridge.get_status()["step"]
                    np.savez_compressed(
                        motion.capture_folder / f"lift-{end_step}.npz",
                        rgb=clip.frames,
                        joints=clip.joints,
                        seed=clip.seed,
                        delta=motion.tcp(arm) - start,
                        query=perception["query"],
                        start_step=start_step,
                        end_step=end_step,
                    )
                evidence = clip.verify(motion.tcp(arm) - start)
                if getattr(motion, "semantic_lift", False):
                    from pyrualean.semantic_lift import check

                    perception["semantic_steps"] = [
                        start_step,
                        motion.bridge.get_status()["step"],
                    ]
                    perception["semantic_evidence"] = check(
                        clip, perception["query"], motion.tcp(arm) - start
                    )
                from pyrualean.multiview_lift import verify_identity

                perception["lift_evidence"] = evidence
                perception["identity_evidence"] = verify_identity(
                    evidence, motion.primitives, clip.seed, perception["query"]
                )
        if clip:
            motion.primitives.contact_frame = None
    return actions


def run(env, args):
    folder = (
        Path(os.environ.get("TRANSFER_LIVE_OUT", OUT / "live"))
        / f"{args.task}-{args.layout}"
        / args.variant
    )
    folder.mkdir(parents=True, exist_ok=True)
    env.reset(seed=[args.layout])
    env.run_reward()
    motion = Motion(env)
    motion.semantic_lift = args.variant == "semantic"
    motion.capture_folder = folder if os.environ.get("TRANSFER_CAPTURE_LIFTS") else None
    motion.primitives.sam3_client = RemoteSam3(args.sam, timeout_s=90)
    query = json.loads((OUT / "queries.json").read_text()).get(
        f"{args.task}-{args.layout}"
    )
    if query is None:
        import re

        instruction = str(motion.bridge.get_obs().get("instruction", ""))
        match = re.search(r"pick up (.+?) by 10 cm", instruction, re.I)
        if not match:
            raise ValueError(f"No public target query in {instruction!r}")
        query = match.group(1)
    operation = "press" if args.task == "press_by_number" else "grasp"
    choice, info = decide(motion, folder, args.variant, operation, query, args)
    # All simulator-only reads below are logged for scoring and are never returned to decide/execute.
    labels = {
        "general_pickup": ["target"],
        "stack_blocks": ["block_0", "block_1", "block_2"],
        "press_by_number": ["button0", "button1", "button2"],
    }[args.task]

    def score_state():
        return dict(
            positions={label: pose(env, label)[0].tolist() for label in labels},
            ratios={label: button_ratio(env, label) for label in labels}
            if operation == "press"
            else {},
        )

    trajectory = [score_state()]
    step = motion.bridge.step

    def record(action):
        r = step(action)
        trajectory.append(score_state())
        return r

    motion.bridge.step = record
    actions = (
        execute(
            motion,
            choice,
            operation,
            info,
            args.variant in ("withdraw", "recover", "views", "verified", "semantic"),
        )
        if choice
        else []
    )
    payload = dict(
        task=args.task,
        layout=args.layout,
        query=query,
        variant=args.variant,
        operation=operation,
        decision=choice,
        perception=info,
        actions=actions,
        scoring_trajectory=trajectory,
    )

    def save(path, data):
        path.write_text(json.dumps(data, indent=2) + "\n")

    if args.variant not in ("verified", "recover", "semantic"):
        save(folder / "result.json", payload)
    if operation == "grasp" and args.variant in (
        "withdraw",
        "recover",
        "verified",
        "semantic",
    ):
        evidence = info.get("lift_evidence") or {}
        stationary = evidence.get("target_remained_at_start", False)
        recovery_folder = (
            folder
            if args.variant in ("verified", "semantic")
            else folder.parent / "recover"
        )
        recovery_folder.mkdir(exist_ok=True)
        recovered = dict(payload, variant=recovery_folder.name, retried=False)
        if stationary:
            # Reacquire the same named target and verify it is still at the original footprint
            # before sending the second hand into the workspace.
            attempt = recovery_folder / "second-view"
            attempt.mkdir(exist_ok=True)
            alternate, seen = decide(
                motion,
                attempt,
                "baseline",
                operation,
                query,
                args,
                exclude_arm=choice["arm"],
            )
            original = info["original"]
            current = seen.get("original", {}).get("center_xyz")
            if (
                alternate
                and current
                and np.linalg.norm(np.asarray(current) - original["center_xyz"])
                < original["width_m"] / 2
            ):
                retreat = motion.execute("home", dict(arm=choice["arm"]))
                if not retreat["result"].get("reached"):
                    recovered.update(
                        actions=[*actions, retreat], retry_blocked="home_incomplete"
                    )
                    save(recovery_folder / "result.json", recovered)
                    return
                second = execute(motion, alternate, operation, seen, True)
                recovered.update(
                    actions=[*actions, retreat, *second],
                    retried=True,
                    second_decision=alternate,
                    second_perception=seen,
                )
        save(recovery_folder / "result.json", recovered)


if __name__ == "__main__":
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--layout", type=int, required=True)
    p.add_argument(
        "--variant",
        choices=[
            "baseline",
            "map",
            "contact",
            "anchored",
            "ggcnn",
            "grconvnet",
            "grconvnet_fit",
            "withdraw",
            "table",
            "recover",
            "verified",
            "semantic",
            "views",
        ],
        required=True,
    )
    p.add_argument("--sam", default="http://127.0.0.1:47821")
    p.add_argument("--models", type=Path, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    add_zero_delay_kit_args(args)
    app = AppLauncher(args).app
    env = make_environment(app, args.task, need_planner=False)
    try:
        run(env, args)
    except Exception:
        traceback.print_exc()
    finally:
        env.close()
        app.close()
