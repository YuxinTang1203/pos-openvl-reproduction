"""Exercise the actual PoS + OpenVL execution path on two bounded RoboDojo fixtures."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import os

if os.environ.get('PYRUA_INTERACTION_SOURCE'):
    sys.path.insert(0, os.environ['PYRUA_INTERACTION_SOURCE'])

import numpy as np

from run_official import REPO, prepare, read, run, write
from score_official import evaluate_lift, records


def fixture(kit, out, continuation, initial=None, offset=None, candidate=None):
    mode = out.name
    bridge = kit.robo._backend.toolkit._primitives.env
    trials = []
    # Archive exact estimator inputs, without feeding evaluator geometry back.
    if hasattr(getattr(kit.general_harness, 'interaction_recovery', None), 'scene'):
        import pyrualean.scene_adaptation as scene_module
        original_measure = scene_module.measure_contact_patch
        packets = []
        def captured_measure(samples, seed, **kwargs):
            result = original_measure(samples, seed, **kwargs)
            arrays = {'seed': np.asarray(seed), 'normal': np.asarray(kwargs.get('normal'))}
            for i, (view, mask, rgb) in enumerate(samples):
                arrays.update({f'rgb{i}':rgb, f'mask{i}':mask, f'pose{i}':view.pose,
                               f'K{i}':np.array([[view.fx,0,view.cx],[0,view.fy,view.cy],[0,0,1]])})
            number = len(packets)
            np.savez_compressed(out/f'contact-input-{number}.npz', **arrays)
            packets.append(result)
            write(out/'contact-estimates.json', packets)
            return result
        scene_module.measure_contact_patch = captured_measure

    def cell(code, phase):
        result = kit.execute_tool("python", {"code": code, "step": {"goal": "task-root", "phase": phase}})
        row = {key: value for key, value in result.result.items()
               if key in ("stdout", "exception", "error", "scene_adaptation", "interaction_perception")}
        trials.append(row)
        write(out / "fixture-result.json", {"mode": mode, "cells": trials})
        memory = getattr(kit.robo._backend.toolkit._primitives, 'instance_geometry', None)
        if memory is not None:
            def plain(value):
                if isinstance(value, np.ndarray):
                    return value.tolist()
                if isinstance(value, dict):
                    return {key: plain(item) for key, item in value.items() if key != 'surface'}
                if isinstance(value, (list, tuple)):
                    return [plain(item) for item in value]
                return value
            write(out / f'instance-state-{len(trials):02d}.json', plain(memory.records))
        print(mode, phase, row, flush=True)
        return row

    initial = initial or [.902, -90.]
    offset = offset or [0., 0.]
    cell(f"robo.move_to([{-.3835+offset[0]}, {-.1409+offset[1]}, {initial[0]}], arm='left', pitch=90, yaw={initial[1]}, path='auto')", "grasp")
    if mode == 'survey':
        for dx, dy, z, yaw in ((.04,-.025,.85,0),(.06,-.04,.89,0),(.08,-.055,.93,0),
                               (.04,-.025,.85,90),(.06,-.04,.89,90),(.08,-.055,.93,90)):
            cell(f"print(robo.move_to([{-.3835+dx}, {-.1409+dy}, {z}], arm='left', pitch=90, yaw={yaw}, path='auto'))\n"
                 "print(robo.locate('the wooden block with light grain texture', camera='cam_head'))", 'observe')
        kit.finish = {'status':'failure', 'summary':'Local visibility survey ended; no task execution.'}
        return {'status':'completed','returncode':0}
    if mode in ("view", "placement", "regrasp", "ambiguous", "empty", "wrong"):
        normal = bridge.get_obs

        def head_only():
            obs = normal()
            return {**obs, "vision": {"cam_head": obs["vision"]["cam_head"]}}

        try:
            bridge.get_obs = head_only
            cell("o = robo.locate('the wooden block with light grain texture', camera='cam_head')\nprint(o)", "observe")
        finally:
            bridge.get_obs = normal
    elif mode == 'occluded':
        reading = cell("o = robo.locate('the wooden block with light grain texture', camera='cam_head')\nprint(o)", "observe")
        if candidate is not None and reading.get('exception'):
            binding = next(reversed(kit.evidence_adapter.groundings))
            cell(f"o = robo.locate_candidate({binding!r}, {candidate})\nprint(o)", 'observe')
        cell("assert o.found and o.center_xyz\nprint(robo.move_to([o.center_xyz[0], o.center_xyz[1], .94], arm='left', pitch=90, yaw=-90, path='auto'))", 'grasp')
    else:
        cell("o = robo.locate('the wooden block with light grain texture', camera='cam_left_wrist')\nprint(o)", "observe")
    grasp = "list(o.center_xyz)" if mode == 'occluded' else "[o.center_xyz[0], o.center_xyz[1], max(.780, o.center_xyz[2])]"
    approach = cell(f"g = {grasp}\n"
                    "m = robo.move_to(g, arm='left', pitch=90, yaw=-90, path='line')\nprint(m)", "grasp")
    if mode == 'occluded' and not approach.get('exception') and not approach.get('error'):
        approach = cell('assert m.reached and not m.blocked and not m.ik_error', 'grasp')
    if not approach.get("error") and not approach.get("exception"):
        if mode == "wrong":
            negative_attempt(kit, cell, mode)
            kit.finish = {"status": "failure", "summary": "Bounded wrong-instance fixture ended."}
            return {"status": "completed", "returncode": 0}
        lifted = cell("contact = robo.state().left\ng = robo.set_gripper('left', robo.CLOSE)\nprint(g)\n"
             "h = robo.state().left\np = list(h.tcp_pos)\np[2] += .06\n"
             "print(robo.move_to(p, arm='left', gripper=robo.CLOSE, pitch=h.pitch, "
             "yaw=h.yaw, roll=h.roll, path='line'))", "grasp")
        if mode == "transport":
            xyz, pitch, yaw = continuation[:3], continuation[3], continuation[4]
            cell(f"print(robo.move_to({xyz!r}, arm='left', gripper=robo.CLOSE, "
                 f"pitch={pitch}, yaw={yaw}, roll=0, path='line'))", "transport")
        elif mode == 'clearance':
            # Local contact-clearance operation, not the official stacking goal:
            # place beside the observed neighbour with a narrow face-to-face gap.
            # Both variants get the same measured geometry and intended relation.
            setup = cell(
                "import numpy as np\nfrom scipy.spatial.transform import Rotation\n"
                "base=robo.locate('the purple block', camera='cam_head')\nprint(base)\n"
                "assert base.found and base.center_xyz\n"
                "destination=[base.center_xyz[0],base.center_xyz[1]-(o.length_m+base.length_m)/2-.003,.90]\n"
                "h=robo.state().left\n"
                "R=Rotation.from_quat([*h.eef_quat[1:],h.eef_quat[0]]).as_matrix() @ Rotation.from_quat([*contact.eef_quat[1:],contact.eef_quat[0]]).as_matrix().T\n"
                "face=np.asarray(o.center_xyz)+[0,o.length_m/2,0]\n"
                "face=np.asarray(h.tcp_pos)+R @ (face-np.asarray(contact.tcp_pos))\n"
                "region={'status':'ok','kind':'plane','xyz_m':face.tolist(),'axis':(R @ np.array([0.,1.,0.])).tolist(),'radius_m':.002,'sigma_m':.002}\n"
                "if hasattr(robo,'set_next_operation'): robo.set_next_operation('left',contact_region=region)\n"
                "print('measured_contact_corridor',region,'destination',destination)", 'observe')
            if not setup.get('exception') and not setup.get('error'):
                transfer = cell("h=robo.state().left\nprint(robo.move_to(destination,arm='left',gripper=robo.CLOSE,pitch=h.pitch,yaw=h.yaw,roll=h.roll,path='auto'))", 'transport')
                if not transfer.get('exception') and not transfer.get('error'):
                    lower = cell("h=robo.state().left\np=list(h.tcp_pos)\np[2]-=.90-contact.tcp_pos[2]\n"
                                 "down=robo.move_to(p,arm='left',gripper=robo.CLOSE,pitch=h.pitch,yaw=h.yaw,roll=h.roll,path='line')\nprint(down)\n"
                                 "assert down.reached and not down.blocked and not down.ik_error", 'place')
                    if not lower.get('exception') and not lower.get('error'):
                        cell("print(robo.set_gripper('left',robo.OPEN))\nh=robo.state().left\np=list(h.tcp_pos)\np[2]+=.10\n"
                             "print(robo.move_to(p,arm='left',gripper=robo.OPEN,pitch=h.pitch,yaw=h.yaw,roll=h.roll,path='line'))", 'retreat')
        elif mode in ("placement", "regrasp", "ambiguous", "empty") and any(report["status"] == "confirmed"
                                         for report in lifted.get("interaction_perception", [])):
            target = approach["scene_adaptation"][-1]["center_xyz_m"]
            support = cell("base = robo.locate('the purple block', camera='cam_head')\nprint(base)\n"
                           "assert base.found and base.center_xyz and base.top_z", "observe")
            if not support.get("error") and not support.get("exception"):
                plan = cell(
                    f"lifted_center = {target!r}\n"
                    "yaw_delta = (base.grasp_yaw - o.grasp_yaw + 45) % 90 - 45\n"
                    "angle = math.radians(yaw_delta)\n"
                    "dx = contact.tcp_pos[0] - lifted_center[0]\n"
                    "dy = contact.tcp_pos[1] - lifted_center[1]\n"
                    "x = base.center_xyz[0] + dx*math.cos(angle) - dy*math.sin(angle)\n"
                    "y = base.center_xyz[1] + dx*math.sin(angle) + dy*math.cos(angle)\n"
                    "z = base.top_z + (contact.tcp_pos[2] - .765) + .0015\n"
                    "yaw = contact.yaw + yaw_delta\n"
                    "print('RGB support pose:', base.center_xyz, base.top_z, base.grasp_yaw)\n"
                    "print('Estimated placement TCP:', (x, y, z), yaw)\n"
                    "above = robo.move_to([x, y, .925], arm='left', gripper=robo.CLOSE, "
                    "pitch=90, yaw=yaw, roll=0, path='line')\nprint(above)\nassert above.reached\n"
                    "lower = robo.move_to([x, y, z], arm='left', gripper=robo.CLOSE, "
                    "pitch=90, yaw=yaw, roll=0, path='line')\nprint(lower)\nassert lower.reached",
                    "place",
                )
                if not plan.get("error") and not plan.get("exception"):
                    cell("opened = robo.set_gripper('left', robo.OPEN)\nprint(opened)\n"
                         "assert opened.opening >= .9\n"
                         "retreat = robo.move_to([x, y, .92], arm='left', gripper=robo.OPEN, "
                         "pitch=90, yaw=yaw, roll=0, path='line')\nprint(retreat)\nassert retreat.reached\n"
                         "print(robo.move_to([x-.07, y-.035, .92], arm='left', gripper=robo.OPEN, "
                         "pitch=90, yaw=yaw, roll=0, path='line'))", "retreat")
                    if mode == "placement":
                        cell("print(robo.locate('the wooden block with light grain texture', camera='cam_head'))",
                             "observe")
                    measured = cell("placed = robo.measure_placed_target('left')\nprint(placed)", "observe")
                    if mode in ("regrasp", "ambiguous") and any(report["status"] == "measured"
                                                  for report in measured.get("scene_adaptation", [])):
                        closed = cell(
                            "point = placed['regrasp_xyz_m']\n"
                            "pitch, yaw, roll = placed['regrasp_angles_deg']\n"
                            "above = [point[0], point[1], point[2] + .09]\n"
                            "pre = robo.move_to(above, arm='left', pitch=pitch, yaw=yaw, roll=roll, path='line')\n"
                            "print(pre)\nassert pre.reached and not pre.blocked\n"
                            "down = robo.move_to(point, arm='left', pitch=pitch, yaw=yaw, roll=roll, path='line')\n"
                            "print(down)\nassert down.reached and not down.blocked\n"
                            "closed = robo.set_gripper('left', robo.CLOSE)\nprint(closed)\nassert closed.holding",
                            "grasp",
                        )
                        if not closed.get("error") and not closed.get("exception"):
                            lift_again(kit, cell, mode == "ambiguous")
                    if mode == "empty" and any(report["status"] == "measured"
                                                             for report in measured.get("scene_adaptation", [])):
                        negative_attempt(kit, cell, mode)
    kit.finish = {"status": "failure", "summary": "Bounded local fixture ended."}
    return {"status": "completed", "returncode": 0}


def negative_attempt(kit, cell, mode):
    """Inject an erroneous contact command while preserving the intended instance."""
    perception = kit.general_harness.interaction_recovery.perception
    target, staging = perception.targets[-1]
    before = perception.before
    arm = "left"
    point = [-.28, -.074, .787] if mode == "empty" else [-.2083, -.0396, .785]

    def bound_close(name, side, grip):
        context = before(name, side, grip)
        if context is None or name != "set_gripper" or side != arm:
            return context
        from pyrualean.hosts import robodojo_tools as tools

        return replace(context, target=target, staging=staging, before=tools._obs(perception.primitives), reason=None)

    perception.before = bound_close
    try:
        approach = cell(f"p = {point!r}\nabove = [p[0], p[1], .92]\n"
                        f"yaw = robo.state().arm({arm!r}).yaw\n"
                        f"m = robo.move_to(above, arm={arm!r}, pitch=90, yaw=yaw, path='auto')\n"
                        "print(m)\nassert m.reached\n"
                        f"m = robo.move_to(p, arm={arm!r}, pitch=90, yaw=yaw, path='line')\n"
                        "print(m)\nassert m.reached\n"
                        f"print(robo.set_gripper({arm!r}, robo.CLOSE))", "grasp")
        if not (approach.get("error") or approach.get("exception")):
            cell(f"h = robo.state().arm({arm!r})\n"
                 "p = [h.tcp_pos[0], h.tcp_pos[1], h.tcp_pos[2] + .06]\n"
                 f"print(robo.move_to(p, arm={arm!r}, gripper=robo.KEEP, "
                 "pitch=h.pitch, yaw=h.yaw, roll=h.roll, path='line'))", "grasp")
    finally:
        perception.before = before


def lift_again(kit, cell, add_competitor):
    perception = kit.general_harness.interaction_recovery.perception
    client = perception.primitives.sam3_client
    original = client.segment_all

    def with_competitor(image, *, text_prompt, **options):
        masks = original(image, text_prompt=text_prompt, **options)
        if text_prompt == "the wooden block with light grain texture":
            # Reproduce the ambiguous detection using a real RGB mask of the support.
            masks = [*masks, *original(image, text_prompt="the purple block", **options)]
        return masks

    if add_competitor:
        client.segment_all = with_competitor
    try:
        cell("h = robo.state().left\n"
             "p = [h.tcp_pos[0], h.tcp_pos[1], h.tcp_pos[2] + .06]\n"
             "print(robo.move_to(p, arm='left', gripper=robo.CLOSE, "
             "pitch=pitch, yaw=yaw, roll=roll, path='line'))", "grasp")
    finally:
        if add_competitor:
            client.segment_all = original


def policy():
    from pyrualean import play

    def agent(prompt, images, kit, *, out_dir, **options):
        out = Path(out_dir)
        protocol = read(out.parents[1] / "protocol.json")
        return fixture(kit, out, protocol['continuation'], protocol.get('initial'), protocol.get('offset'), protocol.get('candidate'))

    play.run_openai_agent = agent
    return play.main()


def score_regrasp(folder, frames, start_step, close_step, lift_step, arm):
    from pyrualean.hosts import robodojo_kinematics as kin

    first, closed, last = (frames[step] for step in (start_step, close_step, lift_step))
    target = np.asarray(first["positions"]["block_2"])
    support = np.asarray(first["positions"]["block_0"])
    rows = [frame for step, frame in frames.items() if start_step < step <= lift_step]
    clearances = [row for row in records(folder / "bench/regrasp-clearance.jsonl")
                  if start_step < row["step"] <= lift_step and "block_0" in row["clearance_m"]]
    complete_clearance = {row["step"] for row in clearances} == set(range(start_step + 1, lift_step + 1))
    support_clearance = min((row["clearance_m"]["block_0"] * 1000 for row in clearances), default=None)
    target_clearance = min((row["clearance_m"]["block_2"] * 1000 for row in clearances
                            if "block_2" in row["clearance_m"]), default=None)
    closed_pose = kin.fk(arm, closed["joints"][arm])
    closed_target = np.asarray(closed["positions"]["block_2"])
    drift = []
    for frame in rows:
        if frame["step"] < close_step:
            continue
        hand = kin.fk(arm, frame["joints"][arm])
        expected = (kin.tcp(hand) + hand[:3, :3] @ closed_pose[:3, :3].T
                    @ (closed_target - kin.tcp(closed_pose)))
        drift.append(np.linalg.norm(expected - frame["positions"]["block_2"]))
    return {"kind": "placed_target_regrasp", "target_lift_mm": float((last["positions"]["block_2"][2] - target[2]) * 1000),
            "peak_rigid_drift_after_close_mm": float(max(drift) * 1000) if drift else None,
            "peak_support_displacement_mm": float(max(np.linalg.norm(np.subtract(frame["positions"]["block_0"], support))
                                                       for frame in rows) * 1000),
            "min_robot_support_collision_bounds_gap_mm": support_clearance,
            "min_robot_target_collision_bounds_gap_mm": target_clearance,
            "complete_collision_bounds_log": complete_clearance,
            "robot_support_geometry_disjoint": (
                True if complete_clearance and support_clearance > 0
                and target_clearance is not None and target_clearance <= 0 else None)}


def score(folder, data, continuation):
    from pyrualean.hosts import robodojo_kinematics as kin

    frames = {row["step"]: row for row in records(folder / "bench/native-feedback-truth.jsonl")}
    reports = [report for cell in data["cells"] for report in cell.get("scene_adaptation", [])]
    audit = []
    for report in reports:
        if report.get("after_native_step") not in frames or report.get("before_native_step") not in frames:
            continue
        before, after = (frames[report[key]] for key in ("before_native_step", "after_native_step"))
        first, last = (np.asarray(frame["positions"]["block_2"]) for frame in (before, after))
        row = {"kind": report["kind"], "status": report["status"],
               "native_steps": after["step"] - before["step"]}
        if report["kind"] == "precontact_view" and report.get("after_xyz_m"):
            a, b = (np.asarray(report[key]) for key in ("before_xyz_m", "after_xyz_m"))
            row["correction_mm"] = ((b - a) * 1000).tolist()
            row["before_contact_xy_error_mm"] = float(np.linalg.norm(a[:2] - first[:2]) * 1000)
            row["after_contact_xy_error_mm"] = float(np.linalg.norm(b[:2] - last[:2]) * 1000)
        elif report["kind"] == "restage_regrasp":
            initial_gripper = kin.fk(report["arm"], before["joints"][report["arm"]])
            requested = kin.orientation(*continuation[3:], 0.)
            expected = (np.asarray(continuation[:3]) + requested @ initial_gripper[:3, :3].T
                        @ (first - kin.tcp(initial_gripper)))
            row["expected_target_xyz_m"] = expected.tolist()
            row["final_target_xyz_m"] = last.tolist()
            row["target_position_error_mm"] = float(np.linalg.norm(expected - last) * 1000)
            if "orientations" in before and "orientations" in after:
                initial_object = kin.rot_from_quat(before["orientations"]["block_2"])
                final_object = kin.rot_from_quat(after["orientations"]["block_2"])
                expected_rotation = requested @ initial_gripper[:3, :3].T @ initial_object
                row["target_orientation_error_deg"] = kin.rotation_error(expected_rotation, final_object)
        elif report["kind"] == "placed_target_height":
            row["target_displacement_during_observation_mm"] = float(np.linalg.norm(last - first) * 1000)
            row["matched_views"] = report["sources"]
            if report["status"] == "measured":
                center = np.asarray(report["center_xyz_m"])
                row["observed_xyz_m"] = center.tolist()
                row["actual_xyz_m"] = last.tolist()
                row["center_xy_error_mm"] = float(np.linalg.norm((center - last)[:2]) * 1000)
                row["center_z_error_mm"] = float((center[2] - last[2]) * 1000)
        audit.append(row)
    if data["mode"] in ("placement", "regrasp", "ambiguous", "empty", "wrong"):
        native_calls = records(folder / "calls.jsonl")
        native = 0
        release = None
        retreats = []
        placed_report = next((r for r in reports if r["kind"] == "placed_target_height"), None)
        regrasp = None
        negative_close = None
        for cell in data["cells"]:
            for reading in cell.get("interaction_perception", []):
                if reading["anchor_xyz_m"] is None:
                    continue
                truth = evaluate_lift(frames, reading["arm"], reading["source_step"],
                                      reading["preclose_native_step"], reading["after_native_step"],
                                      reading["anchor_xyz_m"])
                audit.append({"kind": "grasp", "rgb_status": reading["status"], **truth})
        for line in native_calls:
            before_call = native
            native += line.get("env_steps") or 0
            if (data["mode"] == "wrong" and line["tool"] == "grip"
                    and line["kwargs"].get("gripper") == 1 and native > before_call):
                negative_close = native
            if (line["tool"] == "locate" and line["kwargs"].get("text_prompt") == "the purple block"
                    and line["summary"].get("center_xyz") and native in frames):
                center = np.asarray(line["summary"]["center_xyz"])
                support = np.asarray(frames[native]["positions"]["block_0"])
                audit.append({"kind": "support_localization", "native_step": native,
                              "observed_xyz_m": center.tolist(),
                              "center_xy_error_mm": float(np.linalg.norm((center - support)[:2]) * 1000)})
            if (release is not None and line["tool"] == "locate"
                    and line["kwargs"].get("text_prompt") == "the wooden block with light grain texture"
                    and line["summary"].get("center_xyz") and native in frames):
                center = np.asarray(line["summary"]["center_xyz"])
                actual = np.asarray(frames[native]["positions"]["block_2"])
                audit.append({"kind": "post_placement_localization", "native_step": native,
                              "center_xy_error_mm": float(np.linalg.norm((center - actual)[:2]) * 1000),
                              "center_z_error_mm": float((center[2] - actual[2]) * 1000),
                              "note": line["summary"].get("note")})
            if line["tool"] == "grip" and line["kwargs"].get("gripper") == -1 and line.get("env_steps"):
                release = native
            elif (release is not None and line["tool"] == "move_pose" and line.get("env_steps")
                  and (placed_report is None or native <= placed_report["before_native_step"])):
                retreats.append((native, line["summary"].get("reached")))
            if (release is not None and line["tool"] == "grip" and line["kwargs"].get("gripper") == 1
                    and native > before_call and before_call in frames and native in frames):
                arm = line["kwargs"]["arm"]
                start, end = frames[before_call], frames[native]
                contact_height = kin.tcp(kin.fk(arm, end["joints"][arm]))[2]
                target_height = start["positions"]["block_2"][2]
                audit.append({"kind": "regrasp_close", "close_from_step": before_call, "close_through_step": native,
                              "closed_tcp_z_m": float(contact_height), "target_center_z_m": target_height,
                              "close_height_above_center_mm": float((contact_height - target_height) * 1000),
                              "holding": line["summary"].get("holding")})
                regrasp = (native, arm)
        if regrasp is not None and placed_report is not None and native in frames:
            began = placed_report["after_native_step"]
            audit.append(score_regrasp(folder, frames, began, regrasp[0], native, regrasp[1]))
            if data["mode"] == "empty":
                negative_close = regrasp[0]
        if negative_close in frames and native in frames:
            close_frame, last = frames[negative_close], frames[native]
            effects = {key: float((last["positions"][key][2] - xyz[2]) * 1000)
                       for key, xyz in close_frame["positions"].items()}
            audit.append({"kind": "negative_control", "mode": data["mode"],
                          "selected": "block_2", "lift_by_instance_mm": effects,
                          "runtime_status": next((reading["status"] for cell in reversed(data["cells"])
                                                 for reading in cell.get("interaction_perception", [])
                                                 if reading["preclose_native_step"] < negative_close
                                                 <= reading["after_native_step"]), None)})
        if release in frames and len(retreats) >= 2 and retreats[-1][0] in frames:
            end, reached = retreats[-1]
            after = frames[end]
            moving, support = (np.asarray(after["positions"][key]) for key in ("block_2", "block_0"))
            delta = moving - support
            before_retreat = np.asarray(frames[release]["positions"]["block_2"])
            first_retreat = np.asarray(frames[retreats[0][0]]["positions"]["block_2"])
            angles = []
            for key in ("block_2", "block_0"):
                rotation = kin.rot_from_quat(after["orientations"][key])
                angles.append(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
            drift = float(np.linalg.norm(moving - first_retreat) * 1000)
            xy = float(np.linalg.norm(delta[:2]) * 1000)
            yaw = float(abs((angles[0] - angles[1] + 45) % 90 - 45))
            audit.append({"kind": "fine_placement", "offset_xy_mm": xy,
                          "center_separation_z_mm": float(delta[2] * 1000), "yaw_error_deg_mod_90": yaw,
                          "motion_after_first_withdrawal_mm": drift,
                          "release_to_final_displacement_mm": float(np.linalg.norm(moving - before_retreat) * 1000),
                          "released_step": release, "withdrawn_step": end, "final_retreat_reached": reached,
                          "placed": bool(reached and xy <= 5. and 27. <= delta[2] * 1000 <= 33.
                                         and yaw <= 5. and drift <= 1.)})
    return {**data, "evaluator_only": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("clearance", "survey", "occluded", "view", "transport", "grasp", "placement", "regrasp", "ambiguous", "empty", "wrong"),
                        required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO / "configs/runtime-resolved-interaction-recovery.json")
    parser.add_argument("--continuation", type=float, nargs=5, default=[-.4, -.25, .9, 90., 180.])
    parser.add_argument('--initial', type=float, nargs=2, default=[.902, -90.], metavar=('Z', 'YAW'))
    parser.add_argument('--offset', type=float, nargs=2, default=[0., 0.])
    parser.add_argument('--candidate', type=int, help='Explicit instance chosen from the archived numbered RGB, shared by both variants')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = read(args.config)
    write(out / f"config-{args.mode}.json", config)
    write(out / "protocol.json", {"layout": 46, "continuation": args.continuation, 'initial': args.initial, 'offset': args.offset, 'candidate': args.candidate,
                                  "scope": "Scripted public Python cells, local adaptation only",
                                  "view_fixture": ("Physical arm occlusion; all RGB feeds retained" if args.mode == 'occluded'
                                                   else "Wrist feeds withheld only for view/placement fixtures")})
    from regrasp_contacts import prepare_with_contacts

    run("stack_blocks", 46, args.mode, root=out,
        prepare=prepare_with_contacts if args.mode in ("regrasp", "ambiguous") else prepare,
        entry=[str(Path(__file__).resolve()), "--policy"], budget_s=240)
    folder = out / "stack_blocks-46" / args.mode
    fixture_path = folder / "fixture-result.json"
    if not fixture_path.is_file():
        return 1
    write(out / f"{args.mode}-summary.json", score(folder, read(fixture_path), args.continuation))
    return 0


if __name__ == "__main__":
    if "--policy" in sys.argv:
        sys.argv.remove("--policy")
        raise SystemExit(policy())
    raise SystemExit(main())
