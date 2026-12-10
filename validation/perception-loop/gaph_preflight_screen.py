"""Screen development layouts from RGB and native preflight without executing grasps."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "failure-replay"))
from replay import AppLauncher, Motion, make_environment


def preflight(controller, identity):
    proposals = controller.proposals(identity)
    checks = []
    if not proposals["candidates"]:
        for candidate in proposals["pending_precheck_candidates"][:controller.options.max_attempts]:
            result = controller.validate_candidate(candidate["candidate_id"])
            checks.append(dict(candidate_id=candidate["candidate_id"], **result))
            if result.get("executable"):
                break
    return dict(proposals=proposals, explicit_checks=checks,
                ready=bool(proposals["candidates"]) or any(c.get("executable") for c in checks))


def check_program_contacts(controller, identity):
    from pyrualean.grasp_proposals import precheck_candidate

    record = controller.record(identity)
    request = controller.request(identity)
    proposals = controller.sample(request, record)
    contacts = [item for group in ("feasible", "deferred") for item in proposals[group]
                if item.get("geometry_contact_evidence_id")]
    checks = []
    for candidate in contacts[:controller.options.max_attempts]:
        status, detail = precheck_candidate(controller.robo, controller.provider, candidate, record["measurement"])
        checks.append(dict(candidate_id=candidate["candidate_id"], contact_xyz=candidate["contact_xyz"],
                           evidence_id=candidate["geometry_contact_evidence_id"],
                           status=status, reason=detail.get("reason")))
    return dict(proposed=len(contacts), checks=checks)


def nominal_preflight(robo, provider, identity, record):
    from pyrualean.grasp_proposals import tcp_pose
    from pyrualean.hosts import robodojo_kinematics as kin, robodojo_tools as tools
    from pyrualean.sam3_grasp import PREGRASP_M

    reference = record["reference"]
    measurement = record["measurement"]
    heading = measurement.get("grasp_yaw")
    if reference is None or heading is None:
        return None
    clearance = provider.grasp_clearance(identity, measurement.get("error_estimate_mm"))
    contact = [*reference.center[:2], max(reference.center[2], clearance.rig.table_z + .015)]
    target = tcp_pose(contact, (90., heading, 0.))
    hover = target.copy()
    hover[:3, 3] -= PREGRASP_M * target[:3, 0]
    nominal = dict(pitch=90., yaw=heading, roll=0., contact_xyz=contact)
    fit = clearance.contact_clearance(target)
    if fit.get("reason"):
        return {**nominal, "jaw_fit": fit, "ready": False}
    starts = {arm: robo.state(0).arm(arm).joints for arm in kin.ARMS}
    checks = {arm: tools.check_grasp_approach(arm, robo.state().arm(arm).joints,
               starts, hover, target, clearance, exact=True) for arm in kin.ARMS}
    return {**nominal, "arms": checks, "ready": any("path" in check for check in checks.values())}


def screen(env, out, layout, query, graph, geometry_field, extra_view):
    from pyrualean.adaptive_perception import AdaptivePerception, Options
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    env.reset(seed=[layout])
    toolkit = NativeToolkit(Motion(env).bridge, None, out, colour_only=True,
                            hexashell_sam3_url=os.environ["PYRUALEAN_HEXASHELL_SAM3_URL"])
    try:
        robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
        provider = toolkit.hexashell_perception
        controller = AdaptivePerception(SimpleNamespace(robo=robo), provider,
                                        Options(local=False, active_view=extra_view), provider.log)
        provider.enable_adaptive(controller)
        target = robo.locate(query, camera="cam_head")
        row = dict(layout=layout, query=query, observation=asdict(target))
        if target.found and target.instance_id:
            identity = target.instance_id
            row["nominal"] = nominal_preflight(robo, provider, identity, controller.record(identity))
            row["fast"] = preflight(controller, identity)
            view = row["fast"]["proposals"].get("view_suggestion")
            if extra_view and view is not None:
                ticket = view["view_request_id"]
                row["view_move"] = controller.move_grasp_view(ticket)
                if row["view_move"]["status"] == "OK":
                    row["view_refresh"] = controller.refresh(identity, view_request_id=ticket)
                # A partial wrist motion can still change the current observation.
                row["fast_after_view"] = preflight(controller, identity)
            controller.options = replace(controller.options, online=True)
            request = controller.task_geometry(identity, required_fields=(geometry_field,))
            row["geometry_request"] = request
            if request["status"] == "NEED_GEOMETRY_PROGRAM":
                # Give each condition its own dry-run budget on the same sensor frame.
                controller.pick(identity).pop("precheck", None)
                controller.moves.clear()
                row["replay"] = controller.run_geometry_program(request["request_id"], graph)
                row["with_program"] = preflight(controller, identity)
                if geometry_field == "contact_center":
                    row["program_contact_prechecks"] = check_program_contacts(controller, identity)
        return row
    finally:
        toolkit.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--geometry-field", default="axis", choices=("axis", "contact_center"))
    parser.add_argument("--cases", nargs="+", required=True, metavar="LAYOUT:QUERY")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extra-view", action="store_true", help="Allow one shared wrist observation before replay")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    graph = json.loads(args.program.read_text())
    args.out.mkdir(parents=True)
    launcher = AppLauncher(args)
    from utils.cluttered_generator import UnStableError

    env = make_environment(launcher.app, "general_pickup", need_planner=False, eval_seed=args.seed)
    rows = []
    for case in args.cases:
        layout, query = case.split(":", 1)
        try:
            row = screen(env, args.out / layout, int(layout), query, graph, args.geometry_field, args.extra_view)
        except (UnStableError, OSError, RuntimeError, ValueError) as exc:
            row = dict(layout=int(layout), query=query, error=type(exc).__name__, detail=str(exc))
        rows.append(row)
        (args.out / "screen.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")
        print(layout, row.get("error"), row.get("fast", {}).get("ready"),
              row.get("with_program", {}).get("ready"), flush=True)
    launcher.app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
