"""Replay an archived grasp and record joint tracking, simulator contacts and target motion."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import os
import traceback

from replay import AppLauncher, Motion, make_environment, plain, pose, score


def install_contact_reports():
    from env.robot_manager.robot_manager import RobotManager

    original = RobotManager._get_SceneCfg

    def scene_config(manager, *args, **kwargs):
        config = original(manager, *args, **kwargs)
        for index, used in enumerate(manager.use_scene_cfg):
            if used:
                getattr(config, f"robot{index}").spawn.activate_contact_sensors = True
        return config

    RobotManager._get_SceneCfg = scene_config


def bind_verification(motion, args):
    from pyrualean.adaptive_perception import AdaptivePerception, Options
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    toolkit = NativeToolkit(motion.bridge, None, args.out.with_suffix(""), colour_only=True,
                            hexashell_sam3_url=os.environ["PYRUALEAN_HEXASHELL_SAM3_URL"])
    robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
    provider = toolkit.hexashell_perception
    controller = AdaptivePerception(SimpleNamespace(robo=robo), provider, Options(local=False), provider.log)
    provider.enable_adaptive(controller)
    located = robo.locate(args.verify_query, camera="cam_head")
    record = controller.record(located.instance_id)
    if not record or record["reference"] is None:
        raise RuntimeError("Could not bind the requested instance in the replayed RGB frame")
    return toolkit, controller, record["reference"], located.instance_id


def save_verification_clip(path, controller, target, snapshots, arm, closure):
    import numpy as np
    from pyrualean.hosts.robodojo_native import _plain
    from pyrualean.sam3_grasp import observe

    metadata = dict(target=_plain(asdict(target)), arm=arm, closure=closure,
                    states=[_plain(obs["image_state"]) for obs in snapshots], source_views={})
    arrays = {f"{camera}_{index}": frame["color"] for index, obs in enumerate(snapshots)
              for camera, frame in obs["vision"].items()}
    for camera in snapshots[0]["vision"]:
        view, masks, robot = observe(controller.primitives, snapshots[0], camera, target.query)
        if view is None or robot is None:
            continue
        metadata["source_views"][camera] = dict(shape=view.shape, pose=view.pose.tolist(),
            intrinsic=[[view.fx, 0., view.cx], [0., view.fy, view.cy], [0., 0., 1.]])
        arrays[f"{camera}_robot"] = robot
        arrays[f"{camera}_masks"] = np.asarray(masks, dtype=bool)
    np.savez_compressed(path, metadata=json.dumps(metadata), **arrays)


def verified_transport(controller, identity, arm, xyz, angles, *, search):
    robot = controller.robo
    if not search:
        move = robot.move_to(xyz, arm=arm, gripper=robot.KEEP, path="line", **angles)
        return {"move": asdict(move)}

    from pyrualean.grasp_proposals import native_leg

    record = controller.record(identity)
    clearance = controller.provider.grasp_clearance(identity, record["measurement"].get("error_estimate_mm"))
    clearance.solids = [(solid, points) for solid, points in clearance.solids if str(solid.id) != identity]
    state, start = robot.state(), robot.state(0)
    offsets = [(0., 0.), *((dx * distance, dy * distance) for distance in (.025, .05)
                          for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))]
    pitch, yaw, roll = (angles[name] for name in ("pitch", "yaw", "roll"))
    rejections = []
    for tilt in dict.fromkeys((pitch, *(value for value in (75., 60., 45.) if value < pitch))):
        for dx, dy in offsets:
            goal, orientation = [xyz[0] + dx, xyz[1] + dy, xyz[2]], (tilt, yaw, roll)
            path, reason = native_leg(state, start, arm, goal, orientation, "line", clearance)
            if reason:
                rejections.append(reason)
                continue
            outcome = controller.move_leg(arm, goal, orientation, path, clearance, robot.KEEP)
            return dict(orientation=orientation, goal=goal, precheck_rejections=rejections, **outcome)
    return dict(status="NO_FEASIBLE_GRASP", reason="no_checked_transport_pose", precheck_rejections=rejections)


def diagnose(env, args):
    from collections import Counter
    from contextlib import nullcontext

    import numpy as np
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    env.reset(seed=[args.layout])
    env.run_reward()
    if hasattr(env, "get_score"):
        env.get_score()
    motion = Motion(env)
    tools = motion.tools
    initial_target = pose(env, "target")[0]
    calls = [json.loads(line) for line in args.calls.read_text().splitlines()]
    prefix_calls = [call for call in calls if call["stateful"] and call["index"] < args.descent_call]
    last_call = args.through_call if args.through_call is not None else args.descent_call
    actions = [call for call in calls if call["stateful"] and args.descent_call <= call["index"] <= last_call]
    if (not actions or actions[0]["index"] != args.descent_call or actions[0]["tool"] != "move_pose"
            or actions[-1]["index"] != last_call):
        raise ValueError("The observed range must start at an archived descent and end at a stateful call")
    prefix = [motion.execute(call["tool"], call["kwargs"]) for call in prefix_calls]
    if any(not action["steps"] or not action["result"].get("reached", True) for action in prefix):
        return dict(layout=args.layout, status="prefix_failed", prefix=prefix)

    verification = None
    transport = None
    if args.verify_query:
        from pyrualean.lift_tracking import capture_lift_frames

        if [call["tool"] for call in actions] != ["move_pose", "move_pose", "grip", "move_pose"]:
            raise ValueError("RGB verification requires the archived pregrasp, approach, close and lift")
        toolkit, controller, bound, identity = bind_verification(motion, args)
        snapshots = []
        arm = actions[-1]["kwargs"]["arm"]

    frames, contacts = [], Counter()
    target_origin, target_rotation = pose(env, "target")
    observed_call = actions[0]
    manager = env.scene_manager.layout_manager
    rigid_names = [name for name, kind in manager.instance_type_by_env[0].items() if kind == "rigid"]

    def rigid_positions():
        return {name: plain(manager.get_instance_pose(0, inst_name=name)[0]).tolist() for name in rigid_names}

    rigid_before = rigid_positions() if args.track_rigid else None

    def report(headers, _data):
        for header in headers:
            pair = tuple(str(PhysicsSchemaTools.intToSdfPath(actor)) for actor in (header.actor0, header.actor1))
            if any("/robot" in path for path in pair):
                contacts[tuple(sorted(pair))] += header.num_contact_data

    subscription = get_physx_simulation_interface().subscribe_contact_report_events(report)
    original_act, original_plan = tools._act, tools._plan
    plans = []

    def plan(arm, q, target, path, starts):
        result = original_plan(arm, q, target, path, starts)
        if result[0]:
            plans.append(dict(arm=arm, path=result[1], waypoints=len(result[0]),
                              final_planned_xyz=tools._tcp(arm, result[0][-1])))
        return result

    def act(primitives, state, targets, grips):
        contacts.clear()
        openings = {arm: tools._keep(primitives, state, arm) if grips.get(arm) is None
                    else grips[arm] for arm in targets}
        after, status = original_act(primitives, state, targets, grips)
        target_xyz, target_quat = pose(env, "target")
        rigid_xyz = rigid_positions() if args.track_rigid else None
        for arm, q in targets.items():
            actual = tools._joints(after, arm)
            cmd_tcp, actual_tcp = tools._tcp(arm, q), tools._tcp(arm, actual)
            frames.append(dict(call=observed_call["index"], step=int(status["step"]), arm=arm,
                               command_xyz=cmd_tcp, measured_xyz=actual_tcp,
                               command_opening=openings[arm],
                               measured_opening=tools._opening(after, arm),
                               target_xyz=target_xyz.tolist(), target_quat=target_quat.tolist(),
                               rigid_xyz=rigid_xyz,
                               max_joint_error_rad=float(np.max(np.abs(np.subtract(q, actual)))),
                               tracking_error_m=float(np.linalg.norm(np.subtract(cmd_tcp, actual_tcp))),
                               contacts=[dict(actors=actors, points=count) for actors, count in contacts.items()
                                         if count]))
        return after, status

    tools._act, tools._plan = act, plan
    replay = []
    try:
        for index, observed_call in enumerate(actions):
            capture = capture_lift_frames(motion.primitives, arm, snapshots) if args.verify_query and index else nullcontext()
            with capture:
                outcome = motion.commands[observed_call["tool"]](**observed_call["kwargs"])
            if args.verify_query and index >= 2:
                toolkit._record_step(motion.bridge.get_obs())
            if args.verify_query and index == 2:
                closure = len(snapshots) - 1
                close_hand = controller.robo.state().arm(arm)
            replay.append(dict(call=observed_call["index"], tool=observed_call["tool"],
                               archived=observed_call["summary"], result=outcome))
        if args.verify_query:
            controller.pending_lift[arm] = dict(candidate_id="archived", identity=identity, target=bound,
                candidate={}, start=close_hand, holding=replay[2]["result"]["holding"],
                lift=replay[-1]["result"]["reached"] and not replay[-1]["result"].get("blocked"),
                step=controller.step(), verified=False, frames=snapshots, closure_frame=closure)
            verification = controller.verify(arm)
            if args.transport_m is not None and verification["status"] == "confirmed":
                tools._act, tools._plan = original_act, original_plan
                robot = controller.robo
                hand = robot.state().arm(arm)
                xyz = [*hand.tcp_pos[:2], hand.tcp_pos[2] + args.transport_m]
                angles = {key: observed_call["kwargs"][key] for key in ("pitch", "yaw", "roll")}
                outcome = verified_transport(controller, identity, arm, xyz, angles, search=args.plan_transport)
                transport = dict(**outcome, official=score(env),
                                 target_lift_m=float(pose(env, "target")[0][2]-initial_target[2]),
                                 final_opening=robot.state().arm(arm).gripper)
            if args.save_verification_clip:
                save_verification_clip(args.out.with_suffix(".npz"), controller, bound, snapshots, arm, closure)
    finally:
        tools._act, tools._plan = original_act, original_plan
        del subscription
        if args.verify_query:
            toolkit.close()
    return dict(layout=args.layout, prefix=prefix, archived_descent=actions[0]["summary"],
                descent=replay[0]["result"], actions=replay, plans=plans, frames=frames,
                target_before=dict(xyz=target_origin.tolist(), quat=target_rotation.tolist()),
                rigid_before=rigid_before, target_name=manager.get_instance_name(0, label="target"),
                verification=verification, transport=transport)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", type=int, default=11)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--descent-call", type=int, default=18)
    parser.add_argument("--through-call", type=int, help="Last archived action to trace, such as the short lift")
    parser.add_argument("--track-rigid", action="store_true", help="Record rigid body positions for replay-only scoring")
    parser.add_argument("--verify-query", help="Bind this public query before the recorded pregrasp and verify with RGB")
    parser.add_argument("--save-verification-clip", action="store_true", help="Save RGB and first-frame mask evidence")
    parser.add_argument("--transport-m", type=float, help="Try a checked upward transport only after RGB confirmation")
    parser.add_argument("--plan-transport", action="store_true", help="Check nearby goals if the direct orientation is unavailable")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.transport_m is not None and (not args.verify_query or not 0. < args.transport_m <= .12):
        parser.error("--transport-m requires RGB verification and a distance in (0, 0.12] metres")
    args.enable_cameras = True
    app = AppLauncher(args).app
    completed = False
    try:
        install_contact_reports()
        env = make_environment(app, "general_pickup", need_planner=False, eval_seed=args.seed)
        result = diagnose(env, args)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(result.get("descent", result), flush=True)
        completed = True
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=completed)


if __name__ == "__main__":
    main()
