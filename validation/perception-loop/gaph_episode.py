"""Small matched RoboDojo panel through the production PyRUA main agent."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]


def events(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(root, mode, args):
    out = root / mode
    out.mkdir()
    base = json.loads((ROOT / "source/integrations/migrations/general_harness/ablation_fusion.json").read_text())
    base["openvl"]["config"] = str(ROOT / "source/integrations/migrations/openvl/capabilities_visual.yml")
    registry = args.registry.resolve()
    if mode in ("fast", "l1", "l2", "full_hybrid"):
        base["gaph"] = dict(online=mode in ("l2", "full_hybrid"), recipes=mode in ("l1", "full_hybrid"))
        if args.roma_device:
            base["gaph"]["roma_device"] = args.roma_device
        if args.no_roma:
            base["gaph"]["local"] = False
        if base["gaph"]["recipes"]:
            base["gaph"]["registry"] = str(registry)
    config = out / "config.json"
    config.write_text(json.dumps(base, indent=2) + "\n")
    env = dict(os.environ)
    env.setdefault("ROBODOJO_NUM_ENVS", "1")
    if mode == "B0":
        env.pop("PYRUALEAN_HEXASHELL_SAM3_URL", None)
    if args.prepare_trial:
        from paired import prepare_trial
        prepare_trial(out, args.source)
    # Each arm sees the same public goal. The child runs the production policy.
    env["PYRUA_LOCAL_INSTRUCTION"] = args.instruction
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--policy",
           "--robot", "robodojo_xpl_rgb", "--arm", "cells", "--runtime", "openai",
           "--primitives", "no-vla", "--source-root", str(args.source),
           "--xpolicylab-root", str(args.source / "XPolicyLab"), "--task", args.task,
           "--seed", str(args.layout), "--eval-seed", str(args.seed), "--out", str(out),
           "--model", os.environ["PYRUALEAN_MODEL"], "--base-url", os.environ["PYRUALEAN_BASE_URL"],
           "--api-key-env", "OPENAI_API_KEY", "--images", "on-demand", "--feedback", "pure",
           "--image-max-side", "512", "--max-turns", str(args.requests), "--budget-s", str(args.budget_s),
           "--openai-max-requests", str(args.requests), "--openai-timeout-s", "50",
           "--openai-max-tokens", "1400", "--openai-nudges", "0", "--general-harness-config", str(config),
           "--openai-extra-body", json.dumps(dict(seed=1700 + args.seed, temperature=0.,
               enable_thinking=False, chat_template_kwargs={"enable_thinking": False}))]
    start = monotonic()
    with (out / "runner.log").open("w") as handle:
        completed = subprocess.run(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                   timeout=args.budget_s + 420)
    native = events(out / "hexashell-perception.jsonl")
    planner = events(out / "openai_events.jsonl")
    report = json.loads((out / "result.json").read_text()) if (out / "result.json").is_file() else {}
    generation = report.get("generation") or {}
    queries = [e for e in native if e.get("kind") == "gaph_query"]
    picks = [e for e in queries if "candidates" in e and e.get("status") != "NEED_GEOMETRY_PROGRAM"]
    planner_calls = [e for e in planner if e.get("type", e.get("kind")) == "request"]
    programs = [e for e in native if e.get("kind") == "gaph_geometry_program"]
    lifts = [e for e in native if e.get("kind") == "gaph_lift_verification"]
    stages = [e for e in native if e.get("kind") == "gaph_grasp_stage"]
    online_evidence = {field["evidence_id"] for event in programs if event["layer"] == "L2"
                       for field in event["fields"].values()}
    guided = []
    for event in native:
        if event.get("kind") != "gaph_candidate_selected":
            continue
        supports = sorted(online_evidence.intersection(event.get("evidence_refs") or ()))
        if supports:
            candidate_id = event["candidate_id"]
            guided.append(dict(candidate_id=candidate_id, evidence_ids=supports,
                stages=[dict(stage=e["stage"], status=e["status"]) for e in stages
                        if e["candidate_id"] == candidate_id],
                verification=[e["status"] for e in lifts if e.get("candidate_id") == candidate_id]))
    return dict(mode=mode, config_sha256=sha256(config.read_bytes()).hexdigest(), exit_code=completed.returncode,
        task=args.task, layout=args.layout, seed=args.seed, seconds=monotonic()-start,
        environment={key: report.get(key) for key in ("status", "environment_success", "env_steps", "error")},
        model={key: generation.get(key) for key in ("model", "requests", "prompt_tokens", "input_tokens",
                                                    "output_tokens", "total_tokens", "elapsed_s")},
        model_wait_s=sum(e.get("latency_s", 0.) for e in planner_calls),
        native_events=len(native), grasp_stages=stages, verified_lifts=lifts, l2_guided_grasps=guided,
        statuses=dict(Counter(e["status"] for e in queries)),
        funnel=dict(pick_queries=len(picks),
                    ready_queries=sum(any(c["executable"] for c in e["candidates"]) for e in picks),
                    pending_precheck_queries=sum(bool(e.get("pending_precheck_candidates")) for e in picks),
                    candidate_selected=sum(e.get("kind") == "gaph_candidate_selected" for e in native),
                    close=sum(e["stage"] == "close" for e in stages),
                    test_lift=sum(e["stage"] == "lift" for e in stages),
                    visually_confirmed_grasps=sum(e["status"] == "confirmed" for e in lifts)),
        program_outcomes=dict(Counter(f"{e['layer']}:{e['status']}" for e in programs)),
        contact_program_prechecks=[dict(request_id=e["request_id"], layer=e["layer"], status=e["status"],
                                        precheck=e["contact_precheck"]) for e in programs if "contact_precheck" in e],
        l2_schema_rejections=[e["reason"] for e in native if e.get("kind") == "gaph_program_rejected"],
        gaph_counts={kind: sum(e.get("kind") == kind for e in native) for kind in
                     ("gaph_primary_evidence", "gaph_roma", "gaph_geometry_program", "gaph_view_outcome")},
        sam3_calls=sum(e.get("kind") == "adaptive_sam3" and not e.get("cache_hit") for e in native),
        sam3_hits=sum(e.get("kind") == "adaptive_sam3" and e.get("cache_hit") for e in native),
        trace=str(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--task", default="general_pickup")
    parser.add_argument("--layout", type=int, default=23)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-s", type=int, default=240)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--modes", nargs="+", choices=("B0", "B1", "fast", "l1", "l2", "full_hybrid"), required=True)
    parser.add_argument("--registry", type=Path, default=ROOT / "validation/perception-loop/gaph-registry.json")
    parser.add_argument("--roma-device", choices=("cpu", "cuda"), help="Device for on-demand RoMa inference")
    parser.add_argument("--no-roma", action="store_true", help="Disable RoMa in each GAPH group")
    parser.add_argument("--prepare-trial", action="store_true")
    parser.add_argument("--instruction", default="Pick up the golden waffle cookie by 10 cm. "
                        "If a task geometry query is available, request the target's 3D region before choosing a grasp.")
    args = parser.parse_args()
    args.out.mkdir()
    rows = []
    for mode in args.modes:
        try:
            row = evaluate(args.out.resolve(), mode, args)
        except subprocess.TimeoutExpired:
            row = dict(mode=mode, status="supervisor_timeout")
        rows.append(row)
        (args.out / "panel.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")
        print(mode, row.get("exit_code"), row.get("gaph_counts"), flush=True)


if __name__ == "__main__":
    if "--policy" in sys.argv:
        from pyrualean.hosts import xpolicylab_robodojo_rgb as host
        from pyrualean.play import main as play

        original = host.dump_card

        def card(*args, **kwargs):
            return replace(original(*args, **kwargs), task_language=os.environ["PYRUA_LOCAL_INSTRUCTION"])

        host.dump_card = card
        source_host = host._base
        layout = source_host.lay_out

        def configure_bench(*args, **kwargs):
            import yaml

            bench = layout(*args, **kwargs)
            suite_path = bench / "env_cfg" / f"{kwargs.get('suite', 'arx_x5')}.yml"
            suite = yaml.safe_load(suite_path.read_text())
            config_path = bench / "env_cfg" / "sim" / f"{suite['config']['sim']}.yml"
            config = yaml.safe_load(config_path.read_text())
            config.setdefault("scene", {})["num_envs"] = int(os.environ.get("ROBODOJO_NUM_ENVS", "1"))
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
            if os.environ.get("PYRUA_GAPH_SIM_GPU_UUID"):
                script = bench / "scripts/eval_policy.sh"
                content = script.read_text()
                assignment = 'export CUDA_VISIBLE_DEVICES="${device_id}"'
                if content.count(assignment) != 1:
                    raise RuntimeError("Unable to match the evaluator's CUDA binding in the private bench")
                script.write_text(content.replace(assignment, 'export CUDA_VISIBLE_DEVICES="${PYRUA_GAPH_SIM_GPU_UUID}"'))
            return bench

        source_host.lay_out = configure_bench
        sys.argv.remove("--policy")
        raise SystemExit(play())
    main()
