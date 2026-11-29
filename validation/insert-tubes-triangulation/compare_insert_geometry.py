#!/usr/bin/env python3
"""Paired single-tube RGB insertion on RoboDojo layouts 0 and 54.

Both groups run the same viewing poses, coarse grasp and placement controller.
The precise group applies the measured tip and slot when triangulation passes.
Run with the RoboDojo simulator environment and local SAM3 service.
"""
import argparse
import json
from pathlib import Path
import traceback

from isaaclab.app import AppLauncher

from compare_insert import Bridge, make_environment


# Two clear views of the held tube with the right arm at the staging pose.
VIEWING_POSES = (
    ([-0.095, -0.349, 1.001], -10.25, -41.59),
    ([-0.074, -0.183, 0.961], -10.45, -75.79),
)
RACK_VIEWING_POSES = (
    ([-.196, -.329, 1.060], -9.63, -40.79, 0),
    ([-.127, -.234, 1.053], -3.62, -42.75, 0),
    ([-.117, -.066, 1.044], 5.23, -75.14, 0),
)
MODES = ("coarse", "precise")


def measure_tip(robo, hint, move, progress, precise):
    ids = []
    for xyz, pitch, yaw in VIEWING_POSES:
        if move(xyz, arm="left", pitch=pitch, yaw=yaw) and precise:
            sample = robo.observe_insert_features("cam_left_wrist", tube_hint=hint, holder="right")
            ids.append(sample["observation_id"])
            progress.append(sample)
    fit = None
    if len(ids) == 2:
        try:
            fit = robo.measure_insert_features(ids)["points"]["tube_tip"]
        except ValueError as exc:
            fit = {"xyz_m": None, "status": "unknown", "reason": str(exc)}
        progress.append(fit)
    xyz, pitch, yaw = VIEWING_POSES[0]
    move(xyz, arm="left", pitch=pitch, yaw=yaw)
    return fit["xyz_m"] if fit is not None else None


def run_episode(env, layout, mode, sam3, out, coarse_plan=None, *, hover_tilt=0.):
    import numpy as np
    from pyrualean.hosts import robodojo_kinematics as kin, robodojo_tools as tools
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    env.reset(seed=[layout])
    # Score the single tube explicitly after physical release.
    env.is_episode_end = lambda: False
    bridge = Bridge(env)
    toolkit = NativeToolkit(bridge, sam3, out, colour_only=True)
    robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
    result = {"layout": layout, "variant": mode, "inserted": False,
              "view_steps": 0, "motions": [], "observations": []}

    def move(xyz, *, arm="right", pitch, yaw, roll=0, gripper=0):
        motion = robo.move_to(list(xyz), arm=arm, pitch=pitch, yaw=yaw, roll=roll,
                              gripper=gripper, path="auto")
        result["motions"].append({"arm": arm, "target": list(xyz), "reached": motion.reached,
                                  "final": motion.final_xyz, "ik_error": motion.ik_error,
                                  "blocked": motion.blocked, "path": motion.path})
        return motion.reached

    def stop(reason):
        result["stop_reason"] = reason
        result["native_steps"] = bridge.get_status()["step"]
        return result

    def pose(label):
        values = env.scene_manager.layout_manager.get_instance_pose(0, label=label)
        return [np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)
                .astype(float).reshape(-1) for v in values]

    label = {0: "tube2", 54: "tube1"}[layout]

    precise = mode == "precise"
    late = mode in {"late", "regrasp"}
    early = mode in MODES
    # Freeze the RGB coarse plan within a pair to isolate the alignment correction.
    if coarse_plan is None:
        rack = robo.locate("blue plastic test tube rack")
        if not rack.found or rack.center_xyz is None:
            rack = robo.locate("blue tube rack")
        if not rack.found or rack.center_xyz is None:
            return stop("rack_coarse_localization")
        # Nominal height and a front-right opening, shared across the layouts.
        slot_hint = [float(rack.center_xyz[0]) + 0.071, .012, kin.TABLE_Z + .060]
    else:
        slot_hint = coarse_plan["slot_hint"]
    slot_head = robo.observe_insert_features("cam_head", slot_hint=slot_hint)
    result["observations"].append(slot_head)
    slot = (slot_head["conditional_plane_xyz_m"].get("slot") if coarse_plan is None
            else coarse_plan["slot"])
    if slot is None:
        return stop("head_slot_detection")
    coarse_slot = slot
    fine_slot = None
    if precise:
        slot_wrist = robo.observe_insert_features("cam_right_wrist", slot_hint=slot_hint)
        result["observations"].append(slot_wrist)
        fit = robo.measure_insert_features(
            [slot_head["observation_id"], slot_wrist["observation_id"]]
        )["points"]["slot"]
        result["observations"].append(fit)
        fine_slot = fit["xyz_m"]
    if coarse_plan is None:
        obs = bridge.get_obs()
        rgb = obs["vision"]["cam_head"]["color"]
        masks = sam3.segment_all(rgb, text_prompt="white tube with orange cap", min_score=0.3)
        if not masks:
            return stop("tube_detection")
        target = max(masks, key=lambda item: np.nonzero(item.mask)[1].mean())
        # Same RGB geometry as locate_candidate, using its already chosen mask.
        tube = tools._locate_mask_result(toolkit._primitives, obs, "cam_head", target.mask,
                                        text_prompt=None, score=target.score, min_score=.2)
    else:
        tube = coarse_plan["tube"]
    result["coarse_tube"] = tube
    if tube.get("center_xyz") is None:
        return stop("tube_coarse_localization")
    result["coarse_plan"] = {"slot_hint": slot_hint, "slot": coarse_slot, "tube": tube}
    x, y, _ = tube["center_xyz"]
    gy = tube["grasp_yaw"]
    if not move([x, y, .86], pitch=90, yaw=gy, gripper=-1):
        return stop("pregrasp_motion")
    if not move([x, y, .782], pitch=90, yaw=gy, gripper=-1):
        return stop("grasp_motion")
    grip = robo.set_gripper("right", 1)
    result["grip_opening"] = grip.opening
    if not grip.holding:
        return stop("empty_grasp")
    if not move([x, y, .855], pitch=90, yaw=gy, gripper=1):
        return stop("lift")
    if not move([.12, -.105, .95], pitch=55, yaw=-40, gripper=1):
        return stop("staging")

    # Baseline models the narrow end 59 mm below the grasp along its z axis.
    # Measure that same offset in the held, tilted pose in the precise group.
    holder = robo.state().right
    stage_tcp = np.asarray(holder.tcp_pos)
    stage_rotation = kin.rot_from_quat(holder.eef_quat)
    local_tip = np.array([0., 0., -.059])
    hint = (stage_tcp + stage_rotation @ local_tip).tolist()
    tip_before, _ = pose(label)
    before_views = bridge.get_status()["step"]
    tip = measure_tip(robo, hint, move, result["observations"], precise) if early else None
    moved = robo.home(arm="left") if early else None
    result["view_steps"] = bridge.get_status()["step"] - before_views
    tip_after, _ = pose(label)
    result["staging"] = {
        "nominal_tip_error_mm": float(np.linalg.norm(np.asarray(hint) - tip_before) * 1000),
        "tip_displacement_during_wrist_motion_mm": float(np.linalg.norm(tip_after - tip_before) * 1000),
        "triangulated_tip_error_mm": None if tip is None else float(np.linalg.norm(tip - tip_before) * 1000),
    }
    if moved is not None and not moved.reached:
        return stop("viewing_arm_not_home")
    result["tip_verified"] = tip is not None
    result["slot_verified"] = fine_slot is not None
    result["fully_verified"] = tip is not None and fine_slot is not None
    if fine_slot is not None:
        slot = fine_slot
    if tip is not None:
        local_tip = stage_rotation.T @ (np.asarray(tip) - stage_tcp)
    result["target_slot_xyz_m"] = slot
    result["predicted_local_tip_m"] = local_tip.tolist()
    # Separate bringing the tube upright from translating over the rack.
    if not move([.12, -.105, .95], pitch=0, yaw=0, gripper=1):
        return stop("upright_motion")
    final_rotation = kin.orientation(0, 0, 0)
    upright_state = robo.state().right
    upright_tip = pose(label)[0]
    upright_offset = kin.rot_from_quat(upright_state.eef_quat).T @ (
        upright_tip - upright_state.tcp_pos
    )
    staged_offset = stage_rotation.T @ (tip_after - stage_tcp)
    result["staging"]["tip_shift_in_gripper_after_upright_mm"] = float(
        np.linalg.norm(upright_offset - staged_offset) * 1000
    )
    delta = final_rotation @ local_tip
    tx, ty = np.asarray(slot)[:2] - delta[:2]
    hover = float(slot[2] + .020 - delta[2])
    if not move([tx, ty, .95], pitch=0, yaw=0, gripper=1):
        return stop("high_approach_motion")
    if not move([tx, ty, hover], pitch=hover_tilt, yaw=0, gripper=1):
        return stop("preinsert_motion")

    def score_alignment():
        xyz, quat = pose(label)
        rack_xyz, rack_quat = pose("slot")
        rack_rot = kin.rot_from_quat(rack_quat)
        holes = np.array([[x, y, .03] for x in (-.072, -.036, 0., .036, .072)
                          for y in (-.018, .018)]) @ rack_rot.T + rack_xyz
        distances = np.linalg.norm(holes[:, :2] - np.asarray(coarse_slot)[:2], axis=1)
        truth = holes[np.argmin(distances)]
        axis = kin.rot_from_quat(quat)[:, 1]
        return {
            "tip_xyz_m": xyz.tolist(), "hole_xyz_m": truth.tolist(),
            "lateral_error_mm": float(np.linalg.norm((xyz - truth)[:2]) * 1000),
            "axis_tilt_deg": float(np.rad2deg(np.arccos(np.clip(axis[2], -1, 1)))),
            "tip_height_over_rim_mm": float((xyz[2] - truth[2]) * 1000),
            "gripper_opening": robo.state().right.gripper,
        }

    # Ground truth only scores the current alignment, before or after the RGB loop.
    result["arrival"] = score_alignment()
    approach_state = robo.state().right
    approach_offset = kin.rot_from_quat(approach_state.eef_quat).T @ (
        np.asarray(result["arrival"]["tip_xyz_m"]) - approach_state.tcp_pos
    )
    result["staging"]["tip_shift_in_gripper_after_approach_mm"] = float(
        np.linalg.norm(approach_offset - upright_offset) * 1000
    )
    angles = [hover_tilt, 0., 0.]
    if late:
        before_views = bridge.get_status()["step"]
        alignment = robo.align_held_insert(coarse_slot, holder="right", viewing_poses=RACK_VIEWING_POSES,
                                           regrasp=mode == "regrasp")
        result["alignment"] = alignment
        result["view_steps"] = bridge.get_status()["step"] - before_views
        result["preinsert"] = score_alignment()
        descent = alignment["descent"]
        if descent is None:
            recovery = alignment.get("regrasp")
            if recovery and recovery["status"] != "not_applicable":
                if recovery.get("setdown") is not None:
                    result["terminal_pose"] = result.pop("preinsert")
                return stop(recovery["status"])
            return stop(alignment["status"])
        slot = descent["slot_xyz_m"]
        delta = np.asarray(descent["tip_offset_world_m"])
        angles = descent["angles_deg"]
        # The verification already established the lateral alignment. Keep
        # that exact TCP XY throughout the descent.
        tx, ty = robo.state().right.tcp_pos[:2]
        result["slot_verified"] = result["tip_verified"] = result["fully_verified"] = True
        result["target_slot_xyz_m"] = slot
    else:
        result["preinsert"] = result["arrival"]
    result["slot_error_mm"] = float(np.linalg.norm(
        np.asarray(slot) - result["preinsert"]["hole_xyz_m"]
    ) * 1000)
    # Same commanded depths relative to the chosen opening in both groups.
    for below in (.005, .013):
        if not move([tx, ty, float(slot[2] - below - delta[2])], pitch=angles[0], yaw=angles[1],
                    roll=angles[2], gripper=1):
            break
    robo.set_gripper("right", -1)
    move([tx, ty, .955], pitch=angles[0], yaw=angles[1], roll=angles[2], gripper=-1)
    for _ in range(160):
        env.sim_step(render=False)
    checks = [bool(env.reward_manager.check_once(item, 0)) for item in env._tube_checks(int(label[-1]))]
    result["official_single_tube_checks"] = dict(zip(("depth", "in_rack", "upright"), checks))
    result["inserted"] = all(checks)
    result["released_tip_xyz_m"] = pose(label)[0].tolist()
    return stop("completed")


def main():
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sam3", default="http://127.0.0.1:47821")
    parser.add_argument("--layouts", type=int, nargs="+", choices=(0, 54), default=[0, 54])
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--late-alignment", action="store_true")
    comparison.add_argument("--regrasp", action="store_true", help="Compare late alignment with and without regrasp")
    parser.add_argument("--hover-tilt", type=float, default=0.,
                        help="Apply the same approach pitch to both groups for an optional stress test")
    parser.add_argument("--coarse-plan-from", type=Path,
                        help="Reuse RGB coarse plans from an earlier results JSON")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    plans = {}
    if args.coarse_plan_from is not None:
        for trial in json.loads(args.coarse_plan_from.read_text()):
            if trial.get("coarse_plan"):
                plans.setdefault(trial["layout"], trial["coarse_plan"])
        if any(layout not in plans for layout in args.layouts):
            parser.error("The previous results must include a coarse plan for each requested layout")
    add_zero_delay_kit_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    try:
        from pyrualean.hosts.sam3_service import RemoteSam3

        sam3 = RemoteSam3(args.sam3, timeout_s=30)
        env = make_environment(app)
        results = []
        try:
            for layout in args.layouts:
                plan = plans.get(layout)
                modes = ("late", "regrasp") if args.regrasp else (
                    ("late_control", "late") if args.late_alignment else MODES
                )
                for mode in modes:
                    print(f"Starting layout {layout}, mode={mode}", flush=True)
                    trial = args.out / f"layout-{layout}-{mode}"
                    result = run_episode(env, layout, mode, sam3, trial, coarse_plan=plan,
                                         hover_tilt=args.hover_tilt)
                    plan = result.get("coarse_plan")
                    results.append(result)
                    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
                    print(f"Trial outcome: {result['stop_reason']} inserted={result['inserted']} "
                          f"view_steps={result['view_steps']}", flush=True)
        finally:
            env.close()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
