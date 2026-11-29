"""Run illustrative full-task interventions with a fixed scripted controller."""

import json

import numpy as np

from replay import Motion, plain, pose, score, settle_and_grade


def object_names(env):
    manager = env.scene_manager.layout_manager
    return manager.object_records_by_type["Rigid"].layout_records_by_env[0]


def geometry(env, name):
    from pyrualean.hosts import robodojo_kinematics as kin

    manager = env.scene_manager.layout_manager
    p, q = (plain(value) for value in manager.get_instance_pose(0, inst_name=name))
    vertices = np.asarray(manager.get_instance_bbox_vertices(name, 0), dtype=float).reshape(-1, 3)
    world = vertices @ kin.rot_from_quat(q).T + p
    center = (world.max(axis=0) + world.min(axis=0)) / 2
    _, axes = np.linalg.eigh(np.cov(world[:, :2].T))
    yaw = (np.degrees(np.arctan2(*axes[:, 1][::-1])) + 180) % 180 - 90
    return center, float(np.ptp(world[:, 2])), float(yaw)


class GraspProgram:
    def __init__(self, motion, result, *, lift_recovery=False):
        self.motion = motion
        self.result = result
        self.lift_recovery = lift_recovery

    def do(self, name, **params):
        action = self.motion.execute(name, params)
        self.result["actions"].append(action)
        return action["result"]

    def move(self, x, y, z, *, arm, yaw, gripper, path="auto"):
        return self.do("move_pose", xyz=[float(x), float(y), float(z)], arm=arm,
                       pitch=90., yaw=float(yaw), gripper=gripper, path=path)

    def pick(self, center, yaw, arm):
        x, y, z = center
        z = max(z, .780)
        if not self.move(x, y, .94, arm=arm, yaw=yaw, gripper=-1).get("reached"):
            return False
        if not self.move(x, y, z, arm=arm, yaw=yaw, gripper=-1, path="line").get("reached"):
            return False
        grasp = self.do("grip", arm=arm, gripper=1)
        lift = self.move(x, y, .95, arm=arm, yaw=yaw, gripper=1, path="line")
        if self.lift_recovery and grasp.get("holding") and lift.get("ik_error"):
            self.move(x, y, .95, arm=arm, yaw=yaw, gripper=1, path="auto")
        return bool(grasp.get("holding"))

    def place(self, center, yaw, arm):
        x, y, z = center
        moves = [
            self.move(x, y, .95, arm=arm, yaw=yaw, gripper=1),
            self.move(x, y, z, arm=arm, yaw=yaw, gripper=1, path="line"),
            self.do("grip", arm=arm, gripper=-1),
            self.move(x, y, .95, arm=arm, yaw=yaw, gripper=-1, path="line"),
        ]
        return moves


def pick_target(env, program, result, oracle):
    records = object_names(env)
    target = next(item["inst_name"] for item in records if item.get("label") == "target")
    distractor = next(item["inst_name"] for item in records
                      if item["inst_name"].startswith("power_bank_"))
    result["boundary"] = {
        "target_xyz_m": geometry(env, target)[0].tolist(),
        "distractor_xyz_m": geometry(env, distractor)[0].tolist(),
    }
    name = target if oracle else distractor
    result["decision"] = {"selected_instance": name, "true_instance": target}
    before = pose(env, "target")[0][2]
    center, _, yaw = geometry(env, name)
    result["reported_holding"] = program.pick(center, yaw, "right")
    result["target_lift_m"] = float(pose(env, "target")[0][2] - before)
    result["selected_instance_lift_m"] = float(geometry(env, name)[0][2] - center[2])


def stack(env, program, result, oracle):
    manager = env.scene_manager.layout_manager
    base, middle, top = [manager.get_instance_name(0, f"block_{i}") for i in range(3)]
    base_center, _, base_yaw = geometry(env, base)
    center, height, yaw = geometry(env, middle)
    nominal_middle = base_center + [0, 0, height]
    misplaced = nominal_middle + [0, .037, .006]
    if not program.pick(center, yaw, "right"):
        result["stopped"] = "first_grasp_failed"
        return
    program.place(misplaced, base_yaw, "right")
    for _ in range(30):
        env.sim_step(render=False)
    center, _, yaw = geometry(env, middle)
    result["boundary"] = {
        "nominal_middle_xyz_m": nominal_middle.tolist(),
        "observed_middle_xyz_m": center.tolist(),
        "base_xyz_m": geometry(env, base)[0].tolist(),
    }
    result["decision"] = "stack next layer"
    if oracle and np.linalg.norm((center - nominal_middle)[:2]) > .015:
        result["decision"] = "regrasp and correct previous placement"
        if not program.pick(center, yaw, "right"):
            result["stopped"] = "correction_grasp_failed"
            return
        program.place(nominal_middle + [0, 0, .004], base_yaw, "right")
    center, _, yaw = geometry(env, top)
    if not program.pick(center, yaw, "right"):
        result["stopped"] = "top_grasp_failed"
        return
    program.place(nominal_middle + [0, 0, height + .004], base_yaw, "right")
    program.do("home", arm="both", max_steps=45)
    result["final_centers"] = {name: geometry(env, name)[0].tolist() for name in (base, middle, top)}


def run_controls(env, args):
    layout = {"general_pickup": 14, "stack_blocks": 0}[args.task]
    procedure = {"general_pickup": pick_target, "stack_blocks": stack}[args.task]
    for oracle in (False, True):
        mode = "corrected_observation" if oracle else "incorrect_observation"
        if args.pickup_lift_recovery:
            mode = f"{mode}_lift_retry"
        result = {"task": args.task, "layout": layout, "mode": mode, "actions": []}
        env.reset(seed=[layout])
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
        program = GraspProgram(Motion(env), result, lift_recovery=args.pickup_lift_recovery)
        procedure(env, program, result, oracle)
        result["outcome"] = settle_and_grade(env) if args.task == "stack_blocks" else score(env)
        path = args.out / f"{args.task}-{mode}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"CONTROL {path.name} {result['outcome']}", flush=True)
