"""Record evaluator-only clearance between collision shapes during a local regrasp."""
from itertools import product
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation


def prepare_with_contacts(episode, source):
    from run_official import prepare

    prepare(episode, source)
    client = episode / "bench/src/eval_client"
    runner = client / "eval_env.py"
    old = "            self.take_action_batch([action], env_idx_list=[0])"
    before = """            from src.eval_client.regrasp_contacts import begin_action, end_action
            begin_action(self)
"""
    content = runner.read_text()
    assert content.count(old) == 1
    runner.write_text(content.replace(old, before + old + "\n            end_action(self)"))
    shutil.copy2(__file__, client / Path(__file__).name)


def collision_shapes(stage, bodies):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    transforms = UsdGeom.XformCache()
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy,
                                                      UsdGeom.Tokens.render, UsdGeom.Tokens.guide])
    shapes = []
    for index, path in enumerate(bodies):
        body = stage.GetPrimAtPath(path)
        inverse = transforms.GetLocalToWorldTransform(body).GetInverse()
        for collider in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not collider.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if not UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get():
                continue
            box = bounds.ComputeUntransformedBound(collider).ComputeAlignedRange()
            if box.IsEmpty():
                continue
            transform = transforms.GetLocalToWorldTransform(collider) * inverse
            corners = [transform.Transform(Gf.Vec3d(*corner)) for corner in
                       product(*zip(box.GetMin(), box.GetMax(), strict=True))]
            shapes.append((index, str(collider.GetPath()), np.asarray(corners)))
    return shapes


def world_bounds(shapes, poses):
    indices, _, corners = zip(*shapes, strict=True)
    points = poses[np.asarray(indices)]
    rotations = Rotation.from_quat(points[:, [4, 5, 6, 3]]).as_matrix()
    world = np.asarray(corners) @ rotations.transpose(0, 2, 1) + points[:, None, :3]
    return world.min(axis=1), world.max(axis=1)


def begin_action(env):
    if not hasattr(env, "_regrasp_clearance"):
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        manager = env.scene_manager.layout_manager
        labels = {record["label"]: record["prim_path"]
                  for record in manager.object_records_by_type["Rigid"].layout_records_by_env[0]
                  if record.get("label")}
        robots = env.robot_manager.robot_key
        robot_shapes = collision_shapes(stage, [path for robot in robots
                                                for path in robot.root_physx_view.link_paths[0]])
        object_shapes = {label: collision_shapes(stage, [path]) for label, path in labels.items()}
        Path("regrasp-collision-shapes.json").write_text(json.dumps({
            "robot": [shape[1] for shape in robot_shapes],
            "objects": {label: [shape[1] for shape in shapes] for label, shapes in object_shapes.items()},
        }))
        scene = env.sim.scene
        update = scene.update

        def sample(*args, **kwargs):
            result = update(*args, **kwargs)
            robot_pose = np.concatenate([robot.data.body_link_pose_w[0].cpu().numpy() for robot in robots])
            if robot_shapes:
                lo, hi = world_bounds(robot_shapes, robot_pose)
                for label, shapes in object_shapes.items():
                    if not shapes:
                        continue
                    xyz, quat = manager.get_instance_pose(0, label=label, relative=False)
                    pose = np.r_[xyz.detach().cpu().numpy().ravel(), quat.detach().cpu().numpy().ravel()]
                    a, b = world_bounds(shapes, pose[None])
                    separation = np.maximum(a[:, None] - hi, lo - b[:, None]).max(axis=2).min()
                    earlier = env._regrasp_clearance.get(label, np.inf)
                    env._regrasp_clearance[label] = min(earlier, float(separation))
            return result

        scene.update = sample
        env._regrasp_clearance = {}
    env._regrasp_clearance.clear()


def end_action(env):
    with Path("regrasp-clearance.jsonl").open("a") as file:
        file.write(json.dumps({"step": int(env.take_action_cnt[0]),
                               "clearance_m": env._regrasp_clearance}) + "\n")
