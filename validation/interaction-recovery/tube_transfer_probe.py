"""Test generic identity and feature alignment on a single tube in each rack layout."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from run_official import REPO, prepare, read, run, write
from score_official import records

QUERY = "white tube with orange cap"
# Hold the RGB slot waypoints from the earlier calibrated layout captures fixed.
SLOTS = {0: [.072071, .011425, .825], 54: [.072915, .002610, .825]}
SELECTED = {0: "tube2", 54: "tube1"}
VIEWS = (
    ([-.095, -.349, 1.001], -10.25, -41.59, 0.),
    ([-.074, -.183, .961], -10.45, -75.79, 0.),
    ([.041, -.286, .959], -9.06, -18.34, 0.),
)


def agent(prompt, images, kit, *, out_dir, **options):
    folder = Path(out_dir)
    layout = int(folder.parent.name.rsplit("-", 1)[1])
    phases = {}
    env = kit.robo._backend.toolkit._primitives.env
    recovery_control = read(folder.parents[1] / "probe-options.json")["recovery_control"]

    def cell(name, code, phase):
        receipt = kit.execute_tool("python", {"code": code, "step": {"goal": "selected-tube", "phase": phase}})
        phases[name] = {key: receipt.result[key] for key in
                        ("stdout", "error", "exception", "interaction_perception", "scene_adaptation")
                        if key in receipt.result}
        phases[name]["native_step"] = env.get_status()["step"]
        write(folder / "fixture.json", phases)
        print(name, phases[name], flush=True)
        return not (receipt.result.get("error") or receipt.result.get("exception"))

    def controlled_transfer():
        ground = kit.execute_tool("Visual_Grounding_Tool", {"query": QUERY, "camera": "cam_head"}).result
        bindings = ground.get("binding_ids") or []
        if not bindings:
            phases["ground"] = ground
            write(folder / "fixture.json", phases)
            return
        binding = bindings[0]
        options = ground.get("candidates") or []
        if not options:
            return
        adapter = kit.evidence_adapter
        number = max((item["number"] for item in options), key=lambda nr: np.nonzero(
            adapter._current_candidate(binding, nr)[2])[1].mean())

        if not cell("locate", f"o = robo.locate_candidate({binding!r}, {number})\nprint(o)\nassert o.found",
                    "observe"):
            return
        if not cell("pregrasp", "x, y = o.center_xyz[:2]\ngy = o.grasp_yaw\n"
                    "m = robo.move_to([x,y,.86], arm='right', pitch=90, yaw=gy, gripper=robo.OPEN)\n"
                    "print(m)\nassert m.reached and not m.blocked", "grasp"):
            return
        if not cell("grasp", "m = robo.move_to([x,y,.782], arm='right', pitch=90, yaw=gy, path='line')\n"
                    "print(m)\nassert m.reached and not m.blocked\n"
                    "g = robo.set_gripper('right', robo.CLOSE)\nprint(g)\nassert g.holding", "grasp"):
            return
        if not lift_probe(kit, cell, recovery_control):
            return
        readings = phases["lift"].get("interaction_perception", [])
        if not any(row["status"] == "confirmed" for row in readings):
            return
        if not cell("rotate", "a = robo.move_to([.12,-.105,.95], arm='right', pitch=55, yaw=-40)\n"
                    "print(a)\nassert a.reached and not a.blocked\n"
                    "b = robo.move_to([.12,-.105,.95], arm='right', pitch=0, yaw=0)\n"
                    "print(b)\nassert b.reached and not b.blocked", "transport"):
            return
        align_and_enter(kit, cell, phases, folder, layout)

    controlled_transfer()
    kit.finish = {"status": "failure", "summary": "Bounded tube manipulation probe ended."}
    return {"status": "completed", "returncode": 0}


def lift_probe(kit, cell, recovery_control):
    """Force the observed loss of text segmentation, leaving RGB and point masks intact."""
    from pyrualean import sam3_grasp
    from pyrualean.hosts import robodojo_kinematics as kin, robodojo_tools as tools

    original = sam3_grasp.observe
    start_z = kit.robo.state().right.tcp_pos[2]

    def observe(primitives, obs, camera, query):
        view, masks, robot = original(primitives, obs, camera, query)
        joints = tools._shown(obs).get("right_arm_joint_state")
        if (camera == "cam_right_wrist" and query == QUERY and joints is not None
                and kin.tcp(kin.fk("right", joints))[2] > start_z + .020):
            return view, [], robot
        return view, masks, robot

    if recovery_control:
        sam3_grasp.observe = observe
    try:
        return cell("lift", "h = robo.state().right\n"
                    "m = robo.move_to([*h.tcp_pos[:2],h.tcp_pos[2]+.071], arm='right', "
                    "pitch=h.pitch, yaw=h.yaw, roll=h.roll, path='line')\nprint(m)\nassert m.reached", "grasp")
    finally:
        if recovery_control:
            sam3_grasp.observe = original


def align_and_enter(kit, cell, phases, folder, layout):
    robo = kit.robo
    slot_hint = SLOTS[layout]

    def scan(name, *, static=False, direct=False):
        # Fixture uses the existing RGB landmark detector. All motion corrections
        # consume the same task-independent point/axis interface.
        holder = robo.state().right
        hint = None if static else [*holder.tcp_pos[:2], holder.tcp_pos[2] - .059]
        arguments = (f"slot_hint={slot_hint!r}, alignment={not direct!r}" if static
                     else f"tube_hint={hint!r}, holder='right', alignment=True")
        direct_args = f"tube_hint={hint!r}, holder='right'" if not static else None
        direct_capture = (f"    points.append(robo.observe_insert_features(camera, {direct_args}))\n"
                          if direct_args else "")
        direct_wrist = (f"        points.append(robo.observe_insert_features('cam_left_wrist', {direct_args}))\n"
                        if direct_args else "")
        direct_head = (f"points.append(robo.observe_insert_features('cam_head', {direct_args}))\n"
                       if direct_args else "")
        scan_code = (
            "scans = []\npoints = []\n"
            f"for camera in ('cam_head','cam_right_wrist'):\n"
            f"    scans.append(robo.observe_insert_features(camera, {arguments}))\n"
            f"{direct_capture}"
            f"for xyz, pitch, yaw, roll in {VIEWS!r}:\n"
            "    m = robo.move_to(xyz, arm='left', pitch=pitch, yaw=yaw, roll=roll)\n"
            "    if m.reached and not m.blocked:\n"
            f"        scans.append(robo.observe_insert_features('cam_left_wrist', {arguments}))\n"
            f"{direct_wrist}"
            f"scans.append(robo.observe_insert_features('cam_head', {arguments}))\n"
            f"{direct_head}"
        )
        if not cell(name, scan_code, "observe"):
            return None
        samples = kit._globals["scans"]
        if len(samples) < 2:
            return None
        best, failures = {}, set()
        for size in (3, 2):
            for earlier in combinations(samples[:-1], size - 1):
                batch = [*earlier, samples[-1]]
                try:
                    fit = robo.measure_insert_features([row["observation_id"] for row in batch])["points"]
                except ValueError as exc:
                    failures.add(str(exc))
                    continue
                for key, candidate in fit.items():
                    if candidate.get("status") != "ok":
                        failures.add(f"{key}: {candidate.get('reason')}")
                        continue
                    if key == "tube_tip":
                        error = max(candidate["silhouette_rms_px"])
                    elif direct:
                        error = max(candidate["diagnostics"]["reprojection_error_px"])
                    else:
                        error = candidate["max_reprojection_px"] - .10 * candidate["matched_cells"]
                    previous = best.get(key)
                    if previous is None or error < previous[0]:
                        best[key] = error, candidate
        phases[name]["rgb_samples"] = samples
        phases[name]["fits"] = {key: fit for key, (_, fit) in best.items()}
        phases[name]["fit_failures"] = sorted(failures)
        points = kit._globals["points"]
        if points:
            phases[name]["end_face_samples"] = points
            latest = points[-1]
            fits = []
            for size in (3, 2):
                for earlier in combinations(points[:-1], size - 1):
                    try:
                        reading = robo.measure_insert_features(
                            [row["observation_id"] for row in (*earlier, latest)])["points"].get("tube_tip", {})
                    except ValueError:
                        continue
                    if reading.get("status") == "ok":
                        diag = reading["diagnostics"]
                        fits.append((max(diag["reprojection_error_px"]), -diag["ray_angle_deg"], reading))
            if fits:
                phases[name]["direct_tip"] = min(fits, key=lambda row: row[:2])[2]
        write(folder / "fixture.json", phases)
        key = "slot" if static else "tube_tip"
        result = phases[name]["fits"].get(key)
        if result is None:
            return None
        if "direct_tip" in phases[name]:
            result = {**result, "xyz_m": phases[name]["direct_tip"]["xyz_m"]}
        return result

    def move(name, goal, angles):
        pitch, yaw, roll = angles
        return cell(name, f"m = robo.move_to({list(goal)!r}, arm='right', pitch={pitch}, "
                    f"yaw={yaw}, roll={roll}, path='line')\nprint(m)\nassert m.reached and not m.blocked",
                    "transport")

    destination = scan("destination_features", static=True)
    if destination is None:
        destination = scan("destination_point", static=True, direct=True)
    if destination is None:
        return
    slot = np.asarray(destination["xyz_m"])
    if not move("high", [*slot[:2], .95], (0, 0, 0)):
        return
    fit = scan("initial_features")
    for iteration in range(3):
        if fit is None:
            return
        tip, axis = np.asarray(fit["xyz_m"]), np.asarray(fit["axis_xyz"])
        lateral = np.linalg.norm((tip - slot)[:2])
        tilt = np.degrees(np.arccos(np.clip(axis[2], -1, 1)))
        if lateral <= .0035 and tilt <= 5 and .012 <= tip[2] - slot[2] <= .028:
            break
        clearance = .034 if tilt > 5 else .020
        corrected = robo.feature_alignment_goal("right", tip, slot, direction=[0., 0., 1.],
                                                clearance=clearance, held_axis=axis if tilt > 5 else None)
        if corrected is None or not move(f"correction_{iteration + 1}", *corrected):
            return
        fit = scan(f"features_{iteration + 1}")
    else:
        return
    # First enter slowly with the fitted orientation, then release only below the rim.
    cell("hover", "print(robo.state().right.tcp_pos)", "observe")
    h = robo.state().right
    for label, clearance in (("first_descent", .004), ("entry", -.013), ("seating_descent", -.024)):
        goal = (np.asarray(h.tcp_pos) + [0., 0., float(slot[2] + clearance - tip[2])]).tolist()
        if not move(label, goal, (h.pitch, h.yaw, h.roll)):
            return
    cell("release", "g = robo.set_gripper('right', robo.OPEN)\nprint(g)\nassert g.opening >= .9\n"
         "h = robo.state().right\nm = robo.move_to([*h.tcp_pos[:2],h.tcp_pos[2]+.08], "
         "arm='right', pitch=h.pitch,yaw=h.yaw,roll=h.roll,gripper=robo.OPEN,path='line')\n"
         "print(m)\nassert m.reached", "retreat")


def score(folder, layout):
    from pyrualean.hosts import robodojo_kinematics as kin

    frames = {row["step"]: row for row in records(folder / "bench/native-feedback-truth.jsonl")}
    phases = read(folder / "fixture.json") if (folder / "fixture.json").exists() else {}
    stages = ["grasp", "lift", "rotate", "high", "hover", "first_descent", "entry", "seating_descent", "release"]
    report = {"layout": layout, "selected": SELECTED[layout], "phases": phases}
    if not all(stage in phases and phases[stage].get("native_step") in frames for stage in stages[:2]):
        return report
    label = SELECTED[layout]
    first, lifted = (frames[phases[stage]["native_step"]] for stage in stages[:2])
    report["lift_by_instance_mm"] = {
        name: (lifted["positions"][name][2] - first["positions"][name][2]) * 1000
        for name in ("tube0", "tube1", "tube2")}

    def local_tip(frame):
        hand = kin.fk("right", frame["joints"]["right"])
        return hand[:3, :3].T @ (np.asarray(frame["positions"][label]) - kin.tcp(hand))

    for stage in stages[1:]:
        if stage not in phases or phases[stage]["native_step"] not in frames:
            continue
        frame = frames[phases[stage]["native_step"]]
        tip = np.asarray(frame["positions"][label])
        orient = kin.rot_from_quat(frame["orientations"][label])
        report[stage] = {"tip_xyz_m": tip.tolist(),
                         "rigid_tip_drift_mm": float(np.linalg.norm(local_tip(frame) - local_tip(first)) * 1000),
                         "tilt_deg": float(np.degrees(np.arccos(np.clip(orient[2, 1], -1, 1))))}
        if stage in ("high", "hover", "first_descent", "entry", "seating_descent", "release"):
            rack = kin.rot_from_quat(frame["orientations"]["slot"])
            holes = np.array([[x, y, .03] for x in (-.072, -.036, 0., .036, .072)
                              for y in (-.018, .018)]) @ rack.T + frame["positions"]["slot"]
            hole = min(holes, key=lambda point: np.linalg.norm(point - SLOTS[layout]))
            tcp = kin.tcp(kin.fk("right", frame["joints"]["right"]))
            report[stage].update(lateral_error_mm=float(np.linalg.norm((tip - hole)[:2]) * 1000),
                                 height_over_rim_mm=float((tip[2] - hole[2]) * 1000),
                                 slot_waypoint_xy_error_mm=float(np.linalg.norm(
                                     (SLOTS[layout] - hole)[:2]) * 1000),
                                 tip_relative_to_tcp_xy_mm=((tip - tcp)[:2] * 1000).tolist())
        if stage == "release":
            report[stage]["official_single_tube_checks"] = frame.get("seated", {}).get(label)
            report["inserted"] = bool(report[stage]["official_single_tube_checks"]
                                      and all(report[stage]["official_single_tube_checks"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", type=int, choices=SLOTS, action="append")
    parser.add_argument("--recovery-control", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = read(REPO / "configs/runtime-resolved-interaction-recovery.json")
    write(root / "config-transfer.json", config)
    write(root / "probe-options.json", {"recovery_control": args.recovery_control})
    rows = []
    for layout in args.layout or SLOTS:
        run("insert_tubes", layout, "transfer", root=root, prepare=prepare,
            entry=[str(Path(__file__).resolve()), "--policy"], budget_s=300)
        rows.append(score(root / f"insert_tubes-{layout}" / "transfer", layout))
        write(root / "summary.json", {"fixture_slot_xyz_m": SLOTS, "episodes": rows})


if __name__ == "__main__":
    if "--policy" in sys.argv:
        from pyrualean import play

        sys.argv.remove("--policy")
        play.run_openai_agent = agent
        raise SystemExit(play.main())
    main()
