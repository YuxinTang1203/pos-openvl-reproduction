"""Evaluator-only RoboDojo diagnostic with one fixed controller and geometry interventions."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from time import monotonic
import traceback
from types import SimpleNamespace

import numpy as np

from replay import AppLauncher, Motion, make_environment, pose, score


def ground_truth(env):
    manager = env.scene_manager.layout_manager
    name = manager.get_instance_name(0, label="target")
    from pyrualean.hosts import robodojo_kinematics as kin

    origin, quaternion = pose(env, "target")
    vertices = np.asarray(manager.get_instance_bbox_vertices(name, 0), dtype=float).reshape(-1, 3)
    world = vertices @ kin.rot_from_quat(quaternion).T + origin
    lower, upper = world.min(axis=0), world.max(axis=0)
    center = (lower + upper) / 2
    _, axes = np.linalg.eigh(np.cov((world[:, :2] - center[:2]).T))
    direction = axes[:, 1]
    xy = (world[:, :2] - center[:2]) @ axes
    heading = float(np.degrees(np.arctan2(direction[1], direction[0])))
    height = float(upper[2] - lower[2])
    return dict(center_xyz=center.tolist(), top_z=float(upper[2]), support_z=float(lower[2]),
                length_m=float(np.ptp(xy[:, 1])), width_m=float(np.ptp(xy[:, 0])),
                height_m=height, grasp_yaw=heading + 90., heading=heading)


def substitute(provider, state, identity, truth, group):
    """The same solid the motion checks already use, with the chosen oracle fields changed."""
    from pyrualean.grasp_clearance import GraspClearance

    old = state["measurement"]
    center = truth["center_xyz"]
    correction = np.subtract(center, old["center_xyz"])
    if group == "O1":
        # Keep every measured size and orientation. Translate their reference frame.
        top = float(old["top_z"] + correction[2])
        replacement = dict(center_xyz=center, top_z=top)
    else:
        top = truth["top_z"]
        replacement = {key: truth[key] for key in ("center_xyz", "top_z", "length_m", "width_m",
                                                   "height_m", "grasp_yaw")}
    old.update(replacement)
    original = state["reference"]
    state["reference"] = replace(original, center=tuple(center), top_z=top,
                                 surface=original.surface + [*correction[:2], top-original.top_z])
    # Perturb only the ID selected from the real images. Other obstacle proxies are unchanged.
    def clearance(requested, error_mm):
        solids = []
        for item in provider.host._solids():
            if str(item.id) == identity:
                changes = dict(center=tuple(center[:2]), top=top, bottom=item.bottom + correction[2])
                if group == "O2":
                    changes.update(half=(truth["length_m"]/2, truth["width_m"]/2), heading=truth["heading"],
                                   round=False, bottom=truth["support_z"])
                item = replace(item, **changes)
            solids.append(item)
        return GraspClearance(provider.host.rig, provider.host.driver.chains, solids, requested, error_mm,
                              check_palm=True)

    provider.grasp_clearance = clearance


def replay_pregrasp(controller, identity, program):
    """Exercise a normal proposal request without explicitly asking for a graph."""
    initial = controller.proposals(identity)
    request = initial
    views = []
    while request["status"] == "NEED_VIEW":
        ticket = request["view_suggestion"]["view_request_id"]
        move = controller.move_grasp_view(ticket)
        view = dict(request_id=ticket, move=move)
        views.append(view)
        if move["status"] != "OK":
            break
        view["refresh"] = controller.refresh(identity, view_request_id=ticket)
        request = controller.proposals(identity)
    diagnostics = dict(initial=initial, views=views, request=request)
    if request["status"] != "NEED_GEOMETRY_PROGRAM":
        return diagnostics, request, None
    run = controller.run_geometry_program(request["request_id"], program)
    diagnostics["program"] = run
    proposal = run.get("query_result", request)
    committed = {field["evidence_id"] for field in run.get("fields", {}).values()}
    ready = [*proposal.get("candidates", ()), *proposal.get("fallback_candidates", ())]
    pending = proposal.get("pending_precheck_candidates", ())
    for item in (*ready, *pending):
        candidate_id = item["candidate_id"]
        full = controller.candidates.get(candidate_id, {})
        if not committed.intersection(full.get("evidence_refs", ())):
            continue
        if controller.validate_candidate(candidate_id)["status"] == "OK":
            return diagnostics, proposal, item
    return diagnostics, proposal, None


def trial(env, args, mode):
    from pyrualean.adaptive_perception import AdaptivePerception, Options
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    out = args.out / mode
    start = monotonic()
    env.reset(seed=[args.layout])
    env.run_reward()
    truth = ground_truth(env)
    before_height = pose(env, "target")[0][2]
    public = Motion(env).bridge
    toolkit = NativeToolkit(public, None, out, colour_only=True,
                            hexashell_sam3_url=os.environ["PYRUALEAN_HEXASHELL_SAM3_URL"])
    try:
        robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
        provider = toolkit.hexashell_perception
        gaph = AdaptivePerception(SimpleNamespace(robo=robo), provider,
                                  Options(local=False, active_view=args.replay_pregrasp, online=args.replay_pregrasp),
                                  provider.log)
        provider.enable_adaptive(gaph)
        target = robo.locate(args.query)
        output = dict(mode=mode, task="general_pickup", layout=args.layout, seed=args.seed, actual_model_calls=0,
                      actions=[], optical_reading=asdict(target), truth=truth)
        if target.instance_id and target.center_xyz:
            identity = target.instance_id
            record = gaph.record(identity)
            output["position_error_m"] = float(np.linalg.norm(np.subtract(target.center_xyz, truth["center_xyz"])))
            output["horizontal_error_m"] = float(np.linalg.norm(np.subtract(target.center_xyz[:2], truth["center_xyz"][:2])))
            if mode in ("O1", "O2") and record.get("reference") is not None:
                substitute(toolkit.hexashell_perception, record, identity, truth, mode)
            candidate = None
            if args.replay_pregrasp:
                diagnostics, proposal, candidate = replay_pregrasp(gaph, identity, args.replay_program)
                output["pregrasp_replay"] = diagnostics
            elif args.replay_program is not None:
                output["proposal_before_program"] = gaph.proposals(identity, top_k=1)
                gaph.options = replace(gaph.options, online=True)
                request = gaph.task_geometry(identity, required_fields=("axis",))
                output["geometry_request"] = request
                if request["status"] == "NEED_GEOMETRY_PROGRAM":
                    output["program_replay"] = gaph.run_geometry_program(request["request_id"], args.replay_program)
            if not args.replay_pregrasp:
                proposal = gaph.proposals(identity, top_k=1)
                candidate = proposal["candidates"][0] if proposal["status"] == "OK" else None
            output["proposal"] = proposal
            if candidate is not None:
                output["executed_candidate_id"] = candidate["candidate_id"]
                for stage in ("pregrasp", "approach", "close", "lift"):
                    result = gaph.grasp_motion(candidate["candidate_id"], stage)
                    output["actions"].append(dict(stage=stage, **result))
                    if result["status"] != "OK":
                        break
                else:
                    output["verification"] = gaph.verify(candidate["arm"])
                    if output["verification"]["status"] == "confirmed":
                        arm = candidate["arm"]
                        hand = robo.state().arm(arm)
                        xyz = [*hand.tcp_pos[:2], hand.tcp_pos[2]+.08]
                        output["task_lift"] = asdict(robo.move_to(xyz, arm=arm, path="line"))
        output.update(seconds=monotonic()-start, score=score(env),
                      target_lift_m=float(pose(env, "target")[0][2]-before_height))
        return output
    finally:
        toolkit.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", type=int, default=23)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--query", default="golden waffle cookie")
    parser.add_argument("--modes", nargs="+", choices=("observed", "O1", "O2"),
                        default=("observed", "O1", "O2"),
                        help="Run a single mode per process if repeated resets make the simulator unstable")
    parser.add_argument("--replay-program", type=Path, help="Replay a saved axis graph on actual observations")
    parser.add_argument("--replay-pregrasp", action="store_true",
                        help="Submit the archived graph only if normal grasp proposals request refinement")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.replay_pregrasp and args.replay_program is None:
        parser.error("--replay-pregrasp requires --replay-program")
    if args.replay_program is not None:
        if list(args.modes) != ["observed"]:
            parser.error("--replay-program requires --modes observed")
        args.replay_program = json.loads(args.replay_program.read_text())
    args.enable_cameras = True
    args.out.mkdir(parents=True, exist_ok=False)
    launcher = AppLauncher(args)
    completed = False
    try:
        env = make_environment(launcher.app, "general_pickup", need_planner=False, eval_seed=args.seed)
        rows = []
        for mode in args.modes:
            rows.append(trial(env, args, mode))
            (args.out/"oracle-results.json").write_text(json.dumps(rows, indent=2, default=str)+"\n")
            print(mode, rows[-1].get("score"), rows[-1].get("proposal", {}).get("status"), flush=True)
        completed = True
    except Exception as exc:
        failure = dict(status="error", type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        (args.out/"oracle-error.json").write_text(json.dumps(failure, indent=2)+"\n")
        traceback.print_exc()
        raise
    finally:
        # Each diagnostic process has already saved its JSON and policy logs.
        # It has no pending Replicator writers to wait for at shutdown.
        launcher.app.close(wait_for_replicator=False, skip_cleanup=completed)


if __name__ == "__main__":
    main()
