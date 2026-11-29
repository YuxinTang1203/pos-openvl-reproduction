"""Replay an archived motion prefix, with passive PhysX and controller telemetry."""

import argparse
import json
from pathlib import Path
import sys
from replay import AppLauncher, Motion, ROOT, make_environment, plain


def run(env, args):
    import numpy as np
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import UsdPhysics
    from pyrualean.hosts import robodojo_kinematics as kin, robodojo_tools as tools
    from pyrualean.hosts.sam3_service import RemoteSam3

    episode = json.loads((args.archive / "result.json").read_text())
    calls = list(map(json.loads, (args.archive / "calls.jsonl").open()))
    env.reset(seed=[episode["seed"]])
    env.run_reward()
    print("Reset complete", flush=True)
    motion = Motion(env)
    motion.primitives.sam3_client = RemoteSam3(args.sam)
    manager = env.scene_manager.layout_manager
    name = manager.get_instance_name(0, label=args.label)
    obj = manager.get_scene_object(inst_name=name, env_idx=0)
    joint = manager.get_instance_metadata(inst_name=name, env_idx=0)["passive"][
        "functional"
    ]["press"]["parent_joint"]
    if isinstance(joint, list):
        (joint,) = joint
    stage = omni.usd.get_context().get_stage()
    print("Tracking", name, joint, flush=True)
    from isaaclab.sim import SimulationContext
    import omni.physics.tensors as tensors

    ctx = SimulationContext.instance()
    bodies = [
        str(p.GetPath())
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and name in str(p.GetPath())
    ]
    moving = next(
        p
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.PrismaticJoint) and name in str(p.GetPath())
    )
    cap = str(UsdPhysics.PrismaticJoint(moving).GetBody1Rel().GetTargets()[0])
    robot_links = [
        str(p.GetPath())
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and "/robot" in str(p.GetPath()).lower()
    ]
    physics = tensors.create_simulation_view("torch")
    sensor = physics.create_rigid_contact_view(cap, robot_links)
    print(
        "Force sensor",
        cap,
        sensor.sensor_count,
        sensor.filter_count,
        robot_links,
        flush=True,
    )
    from pxr import PhysicsSchemaTools
    from omni.physx import get_physx_scene_query_interface
    from pxr import Usd

    query = get_physx_scene_query_interface()
    cap_shapes = [
        PhysicsSchemaTools.encodeSdfPath(p.GetPath())
        for p in Usd.PrimRange(stage.GetPrimAtPath(cap))
        if p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    # Independent surface separation from the simulated body transforms, in metres.
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation
    from scipy.spatial import ConvexHull

    cache = UsdGeom.XformCache()

    def mesh_vertices(body):
        prim = stage.GetPrimAtPath(body)
        inverse = cache.GetLocalToWorldTransform(prim).GetInverse()
        meshes = []
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            ancestor = child
            while ancestor != prim and not ancestor.HasAPI(UsdPhysics.CollisionAPI):
                ancestor = ancestor.GetParent()
            if child.IsA(UsdGeom.Mesh) and ancestor.HasAPI(UsdPhysics.CollisionAPI):
                tr = cache.GetLocalToWorldTransform(child) * inverse
                pts = np.array(
                    [
                        tr.Transform(tuple(map(float, v)))
                        for v in UsdGeom.Mesh(child).GetPointsAttr().Get()
                    ]
                )
                meshes.append((str(child.GetPath()), pts))
        return meshes

    fingers = {}
    for body in robot_links:
        if body.rsplit("/", 1)[-1] not in ("link7", "link8"):
            continue
        meshes = mesh_vertices(body)
        print(
            "Finger collision geometry",
            body,
            [(n, len(v)) for n, v in meshes],
            flush=True,
        )
        if meshes:
            pts = np.unique(np.vstack([v for n, v in meshes]), axis=0)
            fingers[body] = (
                physics.create_rigid_body_view(body),
                pts[ConvexHull(pts).vertices],
            )
    cap_view = physics.create_rigid_body_view(cap)
    cap_meshes = mesh_vertices(cap)
    print("Cap collision geometry", [(n, len(v)) for n, v in cap_meshes], flush=True)
    cap_points = max((v for n, v in cap_meshes), key=lambda v: v[:, 2].max())
    face_z = cap_points[:, 2].max()
    face_poly = ConvexHull(cap_points[cap_points[:, 2] > face_z - 0.0001, :2]).equations

    def face_gap():
        cap_pose = plain(cap_view.get_transforms())
        cap_rot = Rotation.from_quat(cap_pose[3:]).as_matrix()
        clearance = {}
        for body, (view, points) in fingers.items():
            pose_now = plain(view.get_transforms())
            local = (
                points @ Rotation.from_quat(pose_now[3:]).as_matrix().T
                + pose_now[:3]
                - cap_pose[:3]
            ) @ cap_rot
            inside = np.all(
                local[:, :2] @ face_poly[:, :2].T + face_poly[:, 2] <= 1e-6, axis=1
            )
            if inside.any():
                clearance[body] = float((local[inside, 2].min() - face_z) * 1000)
        return clearance

    events = []

    def report(headers, data):
        for h in headers:
            actors = [
                str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.actor0, h.actor1)
            ]
            if cap in actors:
                events.append(
                    dict(bodies=actors, event=str(h.type), points=h.num_contact_data)
                )

    subscription = get_physx_simulation_interface().subscribe_contact_report_events(
        report
    )
    substeps = []
    physics_step = ctx.step

    def recorded_physics_step(*a, **kw):
        events.clear()
        result = physics_step(*a, **kw)
        forces = (
            sensor.get_contact_force_matrix(ctx.get_physics_dt())
            .detach()
            .cpu()
            .numpy()
            .reshape(-1, 3)
        )
        active = {
            link: float(np.linalg.norm(f))
            for link, f in zip(robot_links, forces, strict=True)
            if np.linalg.norm(f) > 1.0e-5
        }
        net = (
            sensor.get_net_contact_forces(ctx.get_physics_dt())
            .detach()
            .cpu()
            .numpy()
            .ravel()
            .tolist()
        )
        overlaps = set()

        def hit(h):
            if h.rigid_body in robot_links:
                overlaps.add(h.rigid_body)
            return True

        for shape in cap_shapes:
            query.overlap_shape(*shape, hit, False)
        substeps.append(
            dict(
                force_n=active,
                net_force_n=net,
                face_gap_mm=face_gap(),
                contacts=list(events),
                overlaps=sorted(overlaps),
                **stroke(),
            )
        )
        return result

    ctx.step = recorded_physics_step

    def stroke():
        info = obj.get_joint_info(joint)
        pos, lo, hi = [float(plain(info[k])[0]) for k in ("position", "lower", "upper")]
        return dict(travel_mm=(hi - pos) * 1000, range_mm=(hi - lo) * 1000)

    frames = []
    receipts = []
    probes = []
    step = motion.bridge.step

    def record(action):
        substeps.clear()
        result = step(action)
        q = action[f"{arm}_arm_joint_state"]
        frames.append(
            dict(
                frame=int(motion.bridge.get_status()["step"]),
                call=call["index"],
                tcp=motion.tcp(arm).tolist(),
                planned_tcp=kin.tcp(kin.fk(arm, q)).tolist(),
                target_joints=q,
                physics=list(substeps),
                **stroke(),
            )
        )
        return result

    motion.bridge.step = record
    original = tools.sight.measure

    def measure(first, others, **kw):
        result = original(first, others, **kw)
        if result:
            estimates.append(
                dict(
                    **{
                        k: result[k]
                        for k in ("kind", "views", "height_m", "match")
                        if k in result
                    },
                    other_candidate_groups=[len(group) for group in others],
                    source_mask_pixels=int(first.mask.sum()),
                )
            )
        return result

    from unittest.mock import patch

    for call in calls:
        if call["index"] > args.last_call:
            break
        if call["stateful"] or call["tool"] == "back_project":
            print("Call", call["index"], flush=True)
        if call["tool"] == "back_project":
            estimates = []
            with patch.object(tools.sight, "measure", measure):
                val = tools.back_project(motion.primitives, **call["kwargs"])
            probes.append(
                dict(
                    call=call["index"],
                    params=call["kwargs"],
                    answer=val,
                    fit=estimates,
                    archive=call["summary"],
                )
            )
        if not call["stateful"]:
            continue
        arm = call["kwargs"].get("arm", "right")
        item = motion.execute(call["tool"], call["kwargs"])
        receipts.append(
            dict(
                call=call["index"],
                replay=item,
                original=call["summary"],
                steps=call["env_steps"],
            )
        )
    ctx.step = physics_step
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            dict(
                bodies=bodies,
                instance=name,
                frames=frames,
                receipts=receipts,
                probes=probes,
            ),
            default=lambda v: v.item(),
            indent=2,
        )
    )
    print("Recorded", len(frames), len(probes), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--last-call", type=int, required=True)
    parser.add_argument("--sam", default="http://127.0.0.1:47821")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    add_zero_delay_kit_args(args)
    app = AppLauncher(args).app
    import faulthandler

    faulthandler.dump_traceback_later(85, repeat=True)
    try:
        from env.scene_manager.objects.articulation import ArticulationObject
        from pxr import Usd, UsdPhysics, PhysxSchema

        original_init = ArticulationObject.__init__

        def install_reporters(instance, *a, **kw):
            original_init(instance, *a, **kw)
            for prim in Usd.PrimRange(
                instance.stage.GetPrimAtPath(instance.usd_prim_path)
            ):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(
                        prim
                    ).CreateThresholdAttr().Set(0.0)

        ArticulationObject.__init__ = install_reporters
        env = make_environment(
            app,
            json.loads((args.archive / "result.json").read_text())["task"],
            need_planner=False,
        )
        run(env, args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        if "env" in locals():
            env.close()
        app.close()
