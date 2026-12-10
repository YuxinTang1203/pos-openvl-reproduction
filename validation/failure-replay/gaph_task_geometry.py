"""Check the shared geometry API in the official RoboDojo insertion scene."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import traceback

from replay import AppLauncher, make_environment


def select(kit, variable, query):
    result = kit.execute_tool("Visual_Grounding_Tool", {"query": query, "camera": "cam_head"}).result
    if not result.get("binding_ids") or not result.get("candidates"):
        raise RuntimeError(f"OpenVL did not ground {query!r}: {result}")
    binding = result["binding_ids"][0]
    selection = kit.execute_tool("python", {"code": f"{variable} = robo.locate_candidate({binding!r}, 1)"}).result
    if variable not in kit._globals:
        raise RuntimeError(f"OpenVL candidate selection failed: {selection}")
    return kit._globals[variable], binding


def inspect_scene(env, args):
    import numpy as np
    from compare_insert import Bridge
    from pyrualean.ablation_v17 import build_harness
    from pyrualean.arms import ArmToolkit
    from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    env.reset(seed=[args.layout])
    bridge = Bridge(env)
    toolkit = NativeToolkit(bridge, None, args.out, colour_only=True,
                            hexashell_sam3_url=os.environ["PYRUALEAN_HEXASHELL_SAM3_URL"])
    try:
        robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
        root = Path(__file__).resolve().parents[2]
        migrations = root / "source/integrations/migrations"
        config = json.loads((migrations / "general_harness/ablation_fusion.json").read_text())
        config["openvl"]["config"] = str(migrations / "openvl/capabilities_visual.yml")
        config["gaph"] = dict(online=True, recipes=True,
                              registry=str(root / "validation/perception-loop/gaph-registry.json"))
        kit = ArmToolkit(robo, arm="cells", workspace=args.out / "workspace", images="on-demand", feedback="pure")
        harness = kit.general_harness = build_harness(
            kit, config, "Insert the three tubes into the rack.", initial_images={})
        provider = toolkit.hexashell_perception
        before = kit.gaph.step()
        rack, rack_binding = select(kit, "rack", args.rack)
        tube, tube_binding = select(kit, "tube", args.tube)
        sam3_before, primary_before = provider.segmenter.client.calls, kit.gaph.counters["hexashell"]
        rack_repeat = robo.locate_candidate(rack_binding, 1)
        same_frame = dict(instance_ids=[rack.instance_id, rack_repeat.instance_id],
                          sam3_calls=provider.segmenter.client.calls - sam3_before,
                          primary_calls=kit.gaph.counters["hexashell"] - primary_before)
        report = dict(task="insert_tubes", seed=args.seed, layout=args.layout,
                      rack=asdict(rack), tube=asdict(tube), main_model_calls=0,
                      openvl_bindings={"rack": rack_binding, "tube": tube_binding}, same_frame=same_frame,
                      config=harness.provenance["gaph"])
        if rack.found and tube.found and rack.instance_id and tube.instance_id and rack.instance_id != tube.instance_id:
            operation = "inspect_tube_to_rack_geometry"
            query = robo.task_geometry(tube.instance_id, required_fields=("position", "relative_position"),
                                       reference_instance_ids=(rack.instance_id,), operation_id=operation)
            report["query"] = query
            if query["status"] == "OK":
                expected = np.subtract(tube.center_xyz, rack.center_xyz)
                report["relation_matches_observed_centers"] = bool(np.allclose(
                    query["fields"]["relative_position"]["value"][rack.instance_id], expected))
            # Clearance at an opening requires a measured opening, which this query
            # schema does not claim to provide.
            report["opening_clearance"] = robo.task_geometry(
                rack.instance_id, required_fields=("opening_clearance",), operation_id=operation)
            report["rack_region"] = robo.task_geometry(
                rack.instance_id, required_fields=("region_3d",), operation_id=operation)
            report["relation_after_region"] = robo.task_geometry(
                tube.instance_id, required_fields=("relative_position",),
                reference_instance_ids=(rack.instance_id,), operation_id=operation)
        report["motion_steps"] = kit.gaph.step() - before
        report["counters"] = dict(kit.gaph.counters)
        report["generated_candidates"] = len(kit.gaph.candidates)
        report["passed"] = (report.get("relation_matches_observed_centers", False)
                            and rack_repeat.found and rack_repeat.instance_id == rack.instance_id
                            and same_frame["sam3_calls"] == same_frame["primary_calls"] == 0
                            and set(report["query"]["dependency_versions"]) == {rack.instance_id, tube.instance_id}
                            and report["opening_clearance"]["reason"] == "unsupported_field"
                            and report["rack_region"]["status"] == "OK" and report["rack_region"]["layer"] == "L1"
                            and report["relation_after_region"].get("dependency_versions") == {
                                rack.instance_id: report["rack_region"]["state_version"],
                                tube.instance_id: query["state_version"],
                            }
                            and report["motion_steps"] == 0 and report["generated_candidates"] == 0
                            and kit.gaph.counters["roma"] == kit.gaph.counters["online_trigger"] == 0)
        return report
    finally:
        toolkit.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rack", default="test tube rack")
    parser.add_argument("--tube", default="leftmost test tube")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    args.out.mkdir(parents=True, exist_ok=True)
    launcher = AppLauncher(args)
    passed = False
    try:
        env = make_environment(launcher.app, "insert_tubes", need_planner=False, eval_seed=args.seed)
        report = inspect_scene(env, args)
        (args.out / "task-geometry.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
        print("GAPH insertion geometry:", report["passed"], flush=True)
        passed = report["passed"]
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        (args.out / "task-geometry-error.json").write_text(json.dumps(error, indent=2) + "\n")
        traceback.print_exc()
        raise
    finally:
        launcher.app.close(wait_for_replicator=False, skip_cleanup=passed)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
