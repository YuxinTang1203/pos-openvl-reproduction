"""Discover, validate and freeze read-only AGP recipes on grouped frozen RoboDojo data."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from time import monotonic

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/hexashell"))

from replay import read_packets, replay
from pyrualean.geometry_program import (PROGRAM_HELP, SCHEMA_VERSION, associated_pairs, program_hash, run_program)
from pyrualean.hosts.hexashell_perception import HexaShellPerception, _result
from pyrualean.openai_runtime import image_part
from pyrualean.openai_stream import streaming_transport

REQUEST = ("region_3d",)
DEVELOPMENT = {"press_by_number", "press_by_number_close"}
VALIDATION = {"general_pickup", "general_pickup_close", "stack_blocks", "stack_blocks_close"}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def collect(dataset):
    summaries, samples = [], {"development": [], "validation": []}
    development_cases, validation_cases = [], []
    for scene, target, query, table_z, images, calibration, masks in read_packets(dataset):
        scope = [scene, target]
        split = "development" if scene in DEVELOPMENT else "validation" if scene in VALIDATION else None
        if not split:
            raise ValueError(f"Unassigned frozen scene {scene!r}")
        (development_cases if split == "development" else validation_cases).append(scope)

        def observe(upstream, thing):
            # Use the production HexaShell frame adapter on the frozen upstream Scene.
            frame_reader = object.__new__(HexaShellPerception)
            frame_reader.scene = upstream
            frames = frame_reader.shared_frames(thing) if thing.found else {}
            measurement = _result(thing)
            if associated_pairs(frames, measurement.get("center_xyz")):
                samples[split].append(dict(scope=scope, frames=frames, measurement=measurement, anchors=[],
                                           table_z=table_z))
            summaries.append(dict(scene=scene, target=target, split=split, label=query,
                status="position_available" if measurement.get("center_xyz") else "unavailable",
                frames=[dict(camera=key, capture_step=frame["capture_step"], mask_id=frame["mask_id"],
                             frame_id=frame["frame_id"], score=frame["score"]) for key, frame in frames.items()],
                source_views=len(frames), geometry=measurement))

        old = replay(query, table_z, images, calibration, masks, observe=observe)
        summaries[-1]["prior"] = old
        print(scene, target, summaries[-1]["source_views"], flush=True)
    manifest = dict(dataset_sha256=sha256((dataset / "manifest.json").read_bytes()).hexdigest(),
        development=development_cases, validation=validation_cases, test=[],
        development_hash=program_hash(development_cases), validation_hash=program_hash(validation_cases),
        test_note="Historical frozen scenes are development/validation diagnostics, with no unseen test claim.",
        fixed_scope="Scene-grouped split. Validation samples are not used in model prompts or feedback.")
    return summaries, manifest, samples


def inputs(sample):
    metadata, images = {}, []
    for name, frame in sample["frames"].items():
        buffer = io.BytesIO()
        image = Image.fromarray(frame["rgb"])
        image.thumbnail((384, 384))
        image.save(buffer, format="PNG")
        images.append(image_part(buffer.getvalue()))
        view = frame["view"]
        metadata[name] = dict(shape=view.shape, intrinsics=[view.fx, view.fy, view.cx, view.cy],
                              camera_to_world=view.pose.tolist(), mask_id=frame["mask_id"])
    return metadata, images


def parse_model_program(content):
    text = content.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)


def compare(program, samples, *, seconds=20):
    rows = []
    for sample in samples:
        deadline = monotonic() + seconds
        result = run_program(program, sample, REQUEST, deadline=deadline)
        rows.append(dict(scope=sample["scope"], **result))
    return rows


def quality(rows):
    return sum("region_3d" in row["fields"] for row in rows)


def roma_smoke(sample, device):
    from pyrualean.geometry_program import verify_correspondences
    from pyrualean.roma_correspondence import RoMaMatcher
    from pyrualean.visible_correspondence import measure_visible_feature

    matcher = RoMaMatcher(device=device, cropped=True, align_roll=True, cached_weights_only=True)
    matcher.max_queries = 16
    _, first, second = associated_pairs(sample["frames"], sample["measurement"]["center_xyz"])[0]
    frames = {name: {**sample["frames"][name],
                     "mask": sample["frames"][name]["mask"] & ~sample["frames"][name]["robot"]}
              for name in (first, second)}
    rows = []
    for cache in ("cold", "warm"):
        start = monotonic()
        packet = measure_visible_feature(matcher, {"kind": "point"}, [], frames)
        accepted = verify_correspondences(sample["frames"], packet["constraints"], sample["measurement"],
                                           sample["table_z"])
        rows.append(dict(cache=cache, seconds=monotonic()-start, accepted=accepted,
                         proposed_matches=len(packet["constraints"]), diagnostics=packet["matching_diagnostics"]))
    return dict(scope=sample["scope"], device=device, cameras=[first, second], rows=rows)


def discover(args, samples, output):
    if not samples["development"] or not samples["validation"]:
        raise ValueError("Discovery needs at least one admissible development and independent validation input")
    sample = samples["development"][0]
    calibration, images = inputs(sample)
    system = ("You are the PyRUA Coding Agent discovering read-only geometry programs from documented "
              "frozen RGB and instance observations. Return only one JSON graph. No Python, file, robot or "
              "network operations. Build your own graph with meaningful evidence-dependent control flow. "
              "An anchors node accepts exactly id and op. A one-input node uses inputs: [\"previous_id\"]; "
              "do not add mask_id, camera_views or input keys. The independent evaluator will return "
              "real per-node results. " + PROGRAM_HELP)
    public = dict(requested_fields=REQUEST, diagnostic="L0 has position but no supported 3D region",
                  available_anchor_count=len(sample["anchors"]), cameras=calibration,
                  observed_geometry=sample["measurement"],
                  evidence_goal="Return a 3D box for either valid measured points or multiview outline support.")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": [
        {"type": "text", "text": json.dumps(public)}, *images]}]
    deadline = monotonic() + args.wall_s
    candidates, attempts = [], []
    totals = dict(prompt_tokens=0, completion_tokens=0)
    transport = streaming_transport(os.environ.get("OPENAI_API_KEY"), lambda *_, **__: None)
    for call in range(args.max_calls):
        left = deadline - monotonic()
        if left <= 0 or totals["completion_tokens"] >= args.max_output_tokens:
            break
        max_tokens = min(800, args.max_output_tokens-totals["completion_tokens"])
        # Images count against provider usage. Costs remain unknown unless a verified price is supplied.
        url = args.base_url.rstrip("/") + "/chat/completions"
        start = monotonic()
        attempt = dict(model=args.model, call=call+1, public_input=public, system=system)
        try:
            status, reply = transport(url, dict(model=args.model, messages=messages, temperature=0,
                seed=args.seed, max_tokens=max_tokens, enable_thinking=False,
                chat_template_kwargs={"enable_thinking": False}), min(left, args.request_s))
            attempt.update(http_status=status, seconds=monotonic()-start)
            if status != 200:
                attempts.append(attempt)
                write(output / "discovery-attempts.json", attempts)
                break
            usage = reply.get("usage") or {}
            content = reply["choices"][0]["message"].get("content") or ""
            for field in totals:
                totals[field] += usage.get(field, 0)
            attempt.update(usage=usage, response=content)
            messages.append({"role": "assistant", "content": content})
            try:
                program = parse_model_program(content)
                started = monotonic()
                rows = compare(program, samples["development"])
                candidate_hash = next((row["program_hash"] for row in rows if row["program_hash"]), None)
                feedback = dict(accepted=quality(rows), total=len(rows), elapsed_s=monotonic()-started,
                    nodes=[{key: row[key] for key in ("status", "reason", "trace", "missing_fields")} for row in rows])
                if candidate_hash and quality(rows) > 0:
                    candidates.append((program, candidate_hash, rows))
                attempt.update(program_hash=candidate_hash, development=rows)
            except (ValueError, TypeError, IndexError) as exc:
                feedback = dict(status="REJECTED", reason=type(exc).__name__)
            messages.append({"role": "user", "content": json.dumps(feedback) +
                             " Revise the graph using these development results and the requested fields. "
                             "Every node's input IDs must be in the inputs array. "
                             "A region_3d output must reference a bounds node over a supported set."})
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            attempt.update(error_type=type(exc).__name__, seconds=monotonic()-start)
        attempts.append(attempt)
        write(output / "discovery-attempts.json", attempts)
        if not attempt.get("usage") or totals["prompt_tokens"] >= args.max_prompt_tokens:
            break
    return candidates, attempts, totals


def validate_freeze(candidates, samples, manifest):
    rows, eligible, seen = [], [], set()
    for program, fingerprint, development in candidates:
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        independent = compare(program, samples["validation"])
        supported = {row["scope"][0] for row in independent if row["status"] == "OK"}
        record = dict(program_hash=fingerprint, validation=independent, supported_validation_scenes=sorted(supported),
                      validation_pass=len(supported) >= 2 and quality(independent) == len(independent),
                      l0_supported=0, l0_reason="position_only_on_this_frozen_request")
        rows.append(record)
        if record["validation_pass"]:
            timing = sum(item["seconds"] for item in independent) / len(independent)
            eligible.append((timing, fingerprint, program, len(supported), quality(development)))
    registry = dict(schema=SCHEMA_VERSION, created_at=datetime.now(timezone.utc).isoformat(),
        development_hash=manifest["development_hash"], validation_hash=manifest["validation_hash"],
        dataset_sha256=manifest["dataset_sha256"], provenance="model-generated development-only candidates",
        runtime_sha256=sha256((ROOT / "source/src/pyrualean/geometry_program.py").read_bytes()).hexdigest(),
        recipes=[])
    if eligible:
        timing, fingerprint, program, support, development = min(eligible, key=lambda item: item[:2])
        registry["recipes"].append(dict(id=f"region-{fingerprint[:12]}", fields=list(REQUEST), min_views=2,
            program=program, program_hash=fingerprint, validation_scenes=support,
            development_supported=development, validation_mean_s=timing,
            limitations="coarse visual hull only; no contact or external accuracy certified"))
    return rows, registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--validate-registry", type=Path, help="Replay an existing registry without any model calls")
    parser.add_argument("--roma-smoke", choices=("cpu", "cuda"), help="Run one frozen RoMa pair with cached weights")
    parser.add_argument("--model", default=os.environ.get("PYRUALEAN_MODEL"))
    parser.add_argument("--base-url", default=os.environ.get("PYRUALEAN_BASE_URL"))
    parser.add_argument("--seed", type=int, default=1700)
    parser.add_argument("--max-calls", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--max-output-tokens", type=int, default=1600)
    parser.add_argument("--max-prompt-tokens", type=int, default=12000)
    parser.add_argument("--wall-s", type=int, default=120)
    parser.add_argument("--request-s", type=int, default=45)
    args = parser.parse_args()
    if args.discover and args.validate_registry:
        parser.error("--discover and --validate-registry are separate runs")
    if args.discover and (not args.model or not args.base_url or not os.environ.get("OPENAI_API_KEY")):
        parser.error("--discover requires an existing model, base URL and OPENAI_API_KEY")
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    summaries, manifest, samples = collect(args.dataset)
    write(args.out / "frozen-observations.json", summaries)
    write(args.out / "splits.json", manifest)
    if args.roma_smoke:
        sample = samples["development"][0]
        result = roma_smoke(sample, args.roma_smoke)
        write(args.out / "roma-smoke.json", result)
    candidates, attempts, usage = discover(args, samples, args.out) if args.discover else ([], [], {})
    if args.validate_registry:
        existing = json.loads(args.validate_registry.read_text())
        for recipe in existing["recipes"]:
            program = recipe["program"]
            fingerprint = program_hash(program)
            if fingerprint != recipe["program_hash"]:
                raise ValueError("Invalid frozen recipe hash")
            candidates.append((program, fingerprint, compare(program, samples["development"])))
    rows, registry = validate_freeze(candidates, samples, manifest)
    write(args.out / "validation.json", rows)
    write(args.out / "registry.json", registry)
    write(args.out / "summary.json", dict(observations=len(summaries), model_calls=len(attempts),
        sample_counts={group: len(items) for group, items in samples.items()},
        usage=usage, validated=len(rows), recipes=len(registry["recipes"]), seconds=monotonic()-started,
        external_geometry_accuracy=None))


if __name__ == "__main__":
    main()
