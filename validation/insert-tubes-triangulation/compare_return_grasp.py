#!/usr/bin/env python3
"""Compare regrasp and slip-detection variants through release of one tube."""
import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

from compare_insert import Bridge, make_environment
from compare_insert_geometry import RACK_VIEWING_POSES


class LiftMeasured(Exception):
    """End a pickup-only replay after scoring the lift."""


def run_episode(env, layout, mode, sam3, out, plans, *, stop_after_lift=False, slip_mm=None):
    import numpy as np

    from pyrualean.hosts import robodojo_kinematics as kin
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.robodojo_insert_alignment import CAP_MIDPOINT_M, TUBE_LENGTH_M
    from pyrualean.robodojo_insert_regrasp import CAPWARD_GRASP_M, grasp_and_return, nearby_tube
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    env.reset(seed=[layout])
    env.is_episode_end = lambda: False
    bridge = Bridge(env)
    toolkit = NativeToolkit(bridge, sam3, out, colour_only=True)
    robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
    label = None
    result = {"layout": layout, "variant": mode, "inserted": False, "trace": [],
              "rack_motion_trace": [], "rack_approach_truth": [],
              "stop_after_lift": stop_after_lift}
    monitor_rack = False
    if slip_mm is not None:
        result["slip_injection"] = {"requested_mm": slip_mm, "applied": False}

    def stop(reason):
        result["stop_reason"] = reason
        result["native_steps"] = bridge.get_status()["step"]
        return result

    plan = plans.get(layout)
    if plan is None:
        rack = robo.locate("blue plastic test tube rack")
        if not rack.found or rack.center_xyz is None:
            return stop("rack_coarse_localization")
        slot_hint = [float(rack.center_xyz[0]) + .071, .012, kin.TABLE_Z + .060]
        slot = robo.observe_insert_features("cam_head", slot_hint=slot_hint)
        slot = slot["conditional_plane_xyz_m"].get("slot")
        if slot is None:
            return stop("head_slot_detection")
    else:
        slot = plan["slot"]
    hint = np.asarray(slot)
    result["coarse_slot_m"] = hint.tolist()
    tubes = robo.find_resting_insert_tubes()
    if not tubes:
        return stop("tabletop_tube_not_found")
    if plan is None:
        # Pick the tube furthest toward the front-right workspace of the holder.
        target = max(tubes, key=lambda candidate: candidate["center_xy_m"][0])
        plan = {"slot": slot, "tube": {"center_xyz": target["center_xy_m"]}}
        plans[layout] = plan
    result["coarse_plan"] = plan
    tube = nearby_tube(tubes, np.asarray(plan["tube"]["center_xyz"])[:2])
    if tube is None:
        return stop("tabletop_tube_not_found")
    result["tabletop_tube"] = tube

    def object_pose(name):
        values = env.scene_manager.layout_manager.get_instance_pose(0, label=name)
        return [np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value)
                .astype(float).reshape(-1) for value in values]

    def scored_observer(stage, holder):
        nonlocal monitor_rack, label
        # Simulator poses are used exclusively here, after the motion, for metrics.
        if label is None:
            def distance(name):
                tip, quat = object_pose(name)
                center = tip + .5 * TUBE_LENGTH_M * kin.rot_from_quat(quat)[:, 1]
                return np.linalg.norm(center[:2] - tube["center_xy_m"])

            label = min(("tube0", "tube1", "tube2"), key=distance)
            result["scored_tube"] = label
        tip, quat = object_pose(label)
        rack, rack_quat = object_pose("slot")
        rim = np.array([[x, y, .03] for x in (-.072, -.036, 0., .036, .072)
                        for y in (-.018, .018)]) @ kin.rot_from_quat(rack_quat).T + rack
        target = rim[np.argmin(np.linalg.norm(rim[:, :2] - hint[:2], axis=1))]
        axis = kin.rot_from_quat(quat)[:, 1]
        frame = kin.rot_from_quat(holder.eef_quat)
        local_axis = frame.T @ axis
        local_tip = frame.T @ (tip - holder.tcp_pos)
        log = result["trace"]
        closed = next((sample for sample in log if sample["stage"] == "grip_closed"), None)
        sample = {
            "stage": stage, "step": bridge.get_status()["step"],
            "world_tilt_deg": float(np.degrees(np.arccos(np.clip(axis[2], -1, 1)))),
            "horizontal_error_mm": float(1000 * np.linalg.norm((tip - target)[:2])),
            "axis_local": local_axis.tolist(), "tip_local_m": local_tip.tolist(),
            "tip_xyz_m": tip.tolist(), "slot_xyz_m": target.tolist(), "tcp_xyz_m": list(holder.tcp_pos),
            "gripper_opening": float(holder.gripper),
        }
        if stage == "pre_close":
            capward = CAPWARD_GRASP_M if mode != "previous" else 0.
            tube_grasp = tip + (.5 * TUBE_LENGTH_M + capward) * axis
            axis_xy = axis[:2] / np.linalg.norm(axis[:2])
            jaw_xy = frame[:2, 2] / np.linalg.norm(frame[:2, 2])
            error = 1000 * (np.asarray(holder.tcp_pos) - tube_grasp)[:2]
            sample["grasp_xy_error_mm"] = float(np.linalg.norm(error))
            sample["grasp_lateral_error_mm"] = float(abs(error @ [-axis_xy[1], axis_xy[0]]))
            sample["grasp_axial_error_mm"] = float(abs(error @ axis_xy))
            sample["grasp_yaw_error_deg"] = float(np.degrees(np.arccos(np.clip(abs(jaw_xy @ axis_xy), 0, 1))))
        else:
            first_tip = np.array(closed["tip_local_m"]) if closed else local_tip
            first_axis = np.array(closed["axis_local"]) if closed else local_axis
            sample["relative_tip_drift_mm"] = float(1000 * np.linalg.norm(local_tip - first_tip))
            sample["relative_axis_drift_deg"] = float(np.degrees(np.arccos(np.clip(local_axis @ first_axis, -1, 1))))
        log.append(sample)
        if stage == "vertical_lift" and stop_after_lift:
            raise LiftMeasured
        if stage == "over_rack":
            monitor_rack = True
        elif stage == "after_rack_scan":
            monitor_rack = False

    move_to = robo.move_to

    def inject_slip():
        """Translate the tube capward once, then record a fresh RGB snapshot."""
        manager = env.scene_manager.layout_manager
        tube_object = manager.get_scene_object(0, manager.get_instance_name(0, label))
        before, quat = object_pose(label)
        wrist_before = bridge.get_obs()["vision"]["cam_right_wrist"]["color"].copy()
        displacement = kin.rot_from_quat(quat)[:, 1] * (slip_mm / 1000.)
        tube_object.set_local_pose(translation=(before + displacement).astype(np.float32))
        written, _ = object_pose(label)
        actual = written - before
        if np.linalg.norm(actual - displacement) > .00025:
            raise RuntimeError(f"Injected {slip_mm} mm but measured {1000 * np.linalg.norm(actual):.3f} mm")

        # Publish the new rigid-body pose to Fabric before the camera fence.
        # The zero-dose run takes the same physics step and fresh exposure.
        env.sim_step(render=False)
        bridge.observation = None
        obs = bridge.get_obs()
        new_step = toolkit.state.record(obs, bridge.get_status())
        after, _ = object_pose(label)
        wrist_after = obs["vision"]["cam_right_wrist"]["color"]
        changed = np.abs(wrist_after.astype(np.int16) - wrist_before.astype(np.int16))
        result["slip_injection"].update(applied=True, measured_translation_mm=float(1000 * np.linalg.norm(actual)),
                                        translation_at_capture_mm=float(1000 * np.linalg.norm(after - before)),
                                        wrist_pixels_changed=int(np.count_nonzero(np.any(changed > 20, axis=2))),
                                        recorded_step=new_step, native_step=int(bridge.get_status()["step"]))

    def monitored_move(xyz, **options):
        start_step = bridge.get_status()["step"]
        arm = options["arm"]
        before = None
        if monitor_rack and arm == "right":
            state = robo.state()
            scored_observer("before_rack_correction", state.right)
            before = result["trace"].pop()
            before["recorded_step"] = state.step
        outcome = move_to(xyz, **options)
        commanded_descent = before is not None and xyz[2] < before["tcp_xyz_m"][2] - .001
        if (slip_mm is not None and commanded_descent and outcome.reached and not outcome.blocked
                and not result["slip_injection"]["applied"]):
            inject_slip()
        if monitor_rack:
            state = robo.state()
            scored_observer(f"rack_move_{arm}", state.right)
            sample = result["trace"].pop()
            sample["recorded_step"] = state.step
            result["rack_motion_trace"].append({
                **sample, "start_step": start_step, "arm": arm, "target_xyz_m": list(xyz),
                "reached": outcome.reached, "blocked": outcome.blocked,
            })
            if before is not None:
                shift = np.subtract(sample["tip_local_m"], before["tip_local_m"])
                axis_shift = np.subtract(sample["axis_local"], before["axis_local"])
                truth = {
                    "tcp_drop_mm": 1000 * (before["tcp_xyz_m"][2] - sample["tcp_xyz_m"][2]),
                    "commanded_descent": bool(commanded_descent),
                    "tip_drift_mm": float(1000 * np.linalg.norm(shift)),
                    "cap_drift_mm": float(1000 * np.linalg.norm(shift + CAP_MIDPOINT_M * axis_shift)),
                    "axial_drift_mm": float(1000 * (shift @ before["axis_local"])),
                    "axis_drift_deg": float(np.degrees(np.arccos(np.clip(
                        np.dot(sample["axis_local"], before["axis_local"]), -1., 1.
                    )))),
                    "before": before, "after": sample, "reached": outcome.reached, "blocked": outcome.blocked,
                }
                result["rack_approach_truth"].append(truth)
                if truth["commanded_descent"] and "first_descent_truth" not in result:
                    result["first_descent_truth"] = truth
        return outcome

    robo.move_to = monitored_move

    recovery = {"motions": [], "alignment": None}
    try:
        grasp_and_return(robo, tube, hint.tolist(), RACK_VIEWING_POSES, result=recovery,
                         observer=scored_observer, stable=(mode != "previous"),
                         wrist_refine="components" if mode == "components"
                         else mode in {"wrist", "wrist_tip", "wrist_cap"},
                         verify_cap_slip=mode == "wrist_cap",
                         verify_first_descent=mode == "wrist_tip")
    except LiftMeasured:
        recovery["status"] = "lift_measured"
    result["recovery"] = recovery
    result["stop_reason"] = recovery["status"]
    fit = recovery.get("alignment")
    descent = fit["descent"] if fit else None
    if descent is not None:
        tx, ty = robo.state().right.tcp_pos[:2]
        pitch, yaw, roll = descent["angles_deg"]
        height = descent["slot_xyz_m"][2] - descent["tip_offset_world_m"][2]
        for depth in (.005, .013):
            outcome = robo.move_to([tx, ty, height - depth], arm="right", pitch=pitch,
                                   yaw=yaw, roll=roll, gripper=1, path="line")
            if not outcome.reached or outcome.blocked:
                break
        robo.set_gripper("right", -1)
        robo.move_to([tx, ty, .972], arm="right", pitch=pitch, yaw=yaw, roll=roll, gripper=-1)
        for _ in range(160):
            env.sim_step(render=False)
        checks = [bool(env.reward_manager.check_once(item, 0))
                  for item in env._tube_checks(int(label[-1]))]
        result["inserted"] = all(checks)
        result["official_single_tube_checks"] = dict(zip(("depth", "in_rack", "upright"), checks))
    result["native_steps"] = bridge.get_status()["step"]
    return result


def main():
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--sam3", default="http://127.0.0.1:47821")
    parser.add_argument("--layouts", type=int, nargs="+", default=[0, 54])
    parser.add_argument("--modes", nargs="+",
                        choices=("previous", "guarded", "wrist", "components", "wrist_tip", "wrist_cap"),
                        default=["guarded", "wrist"])
    parser.add_argument("--stop-after-lift", action="store_true")
    parser.add_argument("--slip-mm", type=float,
                        help="Translate the held tube capward after the first rack descent; zero is a sham")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.slip_mm is not None and (not 0 <= args.slip_mm <= 20 or args.stop_after_lift
                                     or not set(args.modes) <= {"wrist_tip", "wrist_cap"}):
        parser.error("--slip-mm requires 0–20 mm and full wrist_tip or wrist_cap episodes")
    add_zero_delay_kit_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    plans = {}
    for row in json.loads(args.plans.read_text()):
        if row.get("coarse_plan"):
            plans.setdefault(row["layout"], row["coarse_plan"])
    app = AppLauncher(args).app
    try:
        from pyrualean.hosts.sam3_service import RemoteSam3

        sam3 = RemoteSam3(args.sam3, timeout_s=30)
        # PyRUA supplies joint commands using its own kinematics.
        env = make_environment(app, need_planner=False)
        results = []
        try:
            for layout in args.layouts:
                for mode in args.modes:
                    print(f"Starting layout {layout}, mode={mode}", flush=True)
                    result = run_episode(env, layout, mode, sam3, args.out / f"layout-{layout}-{mode}",
                                         plans, stop_after_lift=args.stop_after_lift, slip_mm=args.slip_mm)
                    results.append(result)
                    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
                    print(f"Trial outcome: {result['stop_reason']} inserted={result['inserted']}", flush=True)
        finally:
            env.close()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
