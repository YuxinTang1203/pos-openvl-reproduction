"""Episode-scoped orchestration of HexaShell, native grasp checks and AGP."""

from collections import Counter, OrderedDict, deque
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from time import monotonic, perf_counter
from uuid import uuid4

import numpy as np
import cv2

from .lift_tracking import capture_lift_frames, pivot_lift_evidence, selected_motion

from .geometry_program import (FIELDS, PROGRAM_HELP, ProgramRejected, associated_pairs, fit_direction, local_surface_center,
                               load_registry, parse_program, program_hash, run_program, verify_correspondences)
from .grasp_proposals import diverse, native_leg, precheck_candidate, sample_proposals, tcp_pose
from .hexashell_grasp import SHORT_LIFT_M
from .hosts import robodojo_kinematics as kin, robodojo_tools as tools
from .object_state import ObjectState
from .sam3_grasp import associate, bind, expected_region, iou, verify_bound_short_lift

PRIMARY_FIELDS = frozenset({"position", "extents", "support_plane"})
DERIVED_FIELDS = FIELDS | {"relative_position", "local_surface"}
GEOMETRY_GAPS = frozenset({"local_surface", "jaw_contact_clearance", "surface_points",
                           "surface_normal", "axis", "region_3d", "contact_center"})
PROGRAM_CANDIDATE_EVIDENCE = ("geometry_axis_evidence_id", "geometry_surface_evidence_id",
                              "geometry_contact_evidence_id")


@dataclass(frozen=True)
class Options:
    local: bool = True
    active_view: bool = True
    reuse: bool = True
    recipes: bool = False
    online: bool = False
    registry: str | None = None
    roma_device: str = "cuda"
    max_sam3_calls: int = 120
    max_primary: int = 24
    max_roma_episode: int = 8
    max_roma_pick: int = 2
    max_view_episode: int = 8
    max_view_pick: int = 2
    max_raw_candidates: int = 64
    max_expensive_checks: int = 16
    max_attempts: int = 3
    max_top_k: int = 5
    max_online_episode: int = 2
    max_submissions: int = 2
    max_program_steps: int = 16
    max_program_seconds: int = 20
    max_online_seconds: int = 40
    reserve_seconds: int = 30
    max_age_steps: int = 64

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict):
            raise ValueError("gaph must be an object")
        try:
            options = cls(**value)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        for name, default in asdict(cls()).items():
            current = getattr(options, name)
            if type(default) is bool and type(current) is not bool:
                raise ValueError(f"gaph.{name} must be boolean")
            if type(default) is int and (type(current) is not int or not 1 <= current <= default):
                raise ValueError(f"gaph.{name} must be in [1, {default}]")
        if options.roma_device not in ("cuda", "cpu"):
            raise ValueError("gaph.roma_device must be cuda or cpu")
        if options.recipes and not isinstance(options.registry, str):
            raise ValueError("gaph.recipes requires a frozen registry path")
        return options


@dataclass(frozen=True)
class TaskGeometryRequest:
    instance_id: str
    operation_id: str
    request_id: str
    required_fields: tuple
    optional_fields: tuple
    reference_instance_ids: tuple
    expected_state_version: int | None
    constraints: dict
    region_hint: tuple | None
    recover_from: str | None = None
    top_k: int | None = None

    def same_operation_query(self, other):
        return self == replace(other, request_id=self.request_id,
                               expected_state_version=self.expected_state_version)


class AdaptivePerception:
    def __init__(self, kit, provider, options, log):
        self.kit, self.robo, self.provider, self.options = kit, kit.robo, provider, options
        self.primitives = provider.primitives
        self.log = log
        self.episode = uuid4().hex
        self.state = getattr(self.primitives, "instance_geometry", None) or ObjectState()
        self.primitives.instance_geometry = self.state
        self.counters = Counter()
        self.per_pick = {}
        self.requests = {}
        self.candidates = OrderedDict()
        self.proposal_cache = OrderedDict()
        self.moves = {}
        self.contact_failures = {}
        self.released_recoveries = {}
        self.view_requests = {}
        self.view_rejections = set()
        self.pending_lift = {}
        self.matcher = None
        self.scene_revision = 0
        self.remaining = lambda: float("inf")
        self.online_seconds = float(options.max_online_seconds)
        self.online_elapsed = 0.
        self.next_repair = None
        self.feedback = deque(maxlen=4)
        self.registry, self.registry_hash = load_registry(options.registry if options.recipes else None)
        self.origin = self.step()
        self.controlled = False
        self.motion = self.robo._stateful
        self.robo._stateful = self.motion_event

    def step(self):
        return int(self.primitives.env.get_status()["step"])

    def event(self, kind, **data):
        self.log({**data, "kind": kind, "episode_id": self.episode, "native_step": self.step(),
                  "scene_revision": self.scene_revision, "model_turn": getattr(self.kit, "model_turn", None)})

    def runtime_limits(self, remaining, episode_seconds):
        self.remaining = remaining
        self.online_seconds = min(self.options.max_online_seconds, episode_seconds * .20)

    def planner_budget(self):
        request, self.next_repair = self.next_repair, None
        if request is None:
            return None
        pending = self.requests.get(request.request_id)
        record = self.record(request.instance_id)
        if (pending is None or pending["closed"] or record is None or pending["version"] != record["version"]
                or record["status"] not in ("VALID", "PARTIAL")):
            return None
        pick = self.pick(request.instance_id)
        if pick["repair_call"] or not self.online_available():
            return None
        cap = min(self.online_seconds-self.online_elapsed, self.remaining()-self.options.reserve_seconds)
        if cap < 3.:
            return None
        pick["repair_call"] += 1
        self.counters["repair_call"] += 1
        fields = ", ".join(pending["needed"])
        context = (f"GAPH has an unresolved geometry request {request.request_id} for instance "
                   f"{request.instance_id} (fields: {fields}). Use the observation references and source "
                   "availability in the latest GAPH tool feedback. If those sources can resolve the gap, "
                   "submit a read-only program in this Python cell. If the result provides usable grasp "
                   "candidates, you can continue from its query_result within the same cell. Request "
                   "another observation only for a concrete evidence gap.")
        return cap, context

    def online_available(self):
        return self.online_elapsed < self.online_seconds and self.remaining() > self.options.reserve_seconds

    def planner_cost(self, elapsed, request_count):
        self.online_elapsed += elapsed
        self.event("agp_main_agent_continuation", seconds=elapsed, api_calls=request_count)

    def pick(self, identity):
        return self.per_pick.setdefault(identity, Counter())

    def take_primary(self):
        if self.counters["hexashell"] >= self.options.max_primary or self.remaining() <= 0:
            return False
        self.counters["hexashell"] += 1
        return True

    def record(self, identity):
        return self.state.records.get(str(identity), {}).get("adaptive")

    def mask_binding(self, camera, mask, prompt):
        digest = sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()
        return (self.episode, self.step(), camera, digest, prompt)

    def cached_measurement(self, binding):
        identity = self.state.bindings.get(binding)
        record = self.record(identity)
        if record and record["status"] in ("VALID", "PARTIAL") and record["source_step"] == self.step():
            self.event("gaph_primary_cache_hit", instance_id=identity, version=record["version"])
            return record["measurement"]
        return None

    def record_primary(self, thing, measurement, binding, *, expected_instance_id=None):
        identity = measurement.get("instance_id")
        if expected_instance_id is not None and identity != expected_instance_id:
            return {**measurement, "found": False, "instance_id": expected_instance_id,
                    "identity_ambiguous": True, "status": "IDENTITY_AMBIGUOUS",
                    "geometry_error": "remeasured_instance_changed"}
        if not identity:
            return measurement
        capture = self.step()
        if measurement.get("found") and thing.step != capture:
            return {**measurement, "found": False, "status": "STATE_STALE", "geometry_error": "outdated_capture"}
        old = self.record(identity)
        frames = self.provider.shared_frames(thing) if thing.found else {}
        query = thing.label
        reference = None
        # Upstream's loose nearest-by-text recovery is not instance proof.
        if old and thing.found:
            previous = old.get("reference")
            fallback = any(str(note).startswith("not found ") for note in thing.notes)
            overlap = 0.
            if previous is not None:
                for name, frame in frames.items():
                    expected = expected_region(frame["view"], previous.surface, frame["robot"])
                    _, _, score = associate(expected, [frame["mask"] & ~frame["robot"]])
                    overlap = max(overlap, score)
            ambiguous = False
            if binding is not None and len(self.state.records) > 1:
                scores = []
                for other_id, entry in self.state.records.items():
                    rival = entry.get("adaptive", {}).get("reference")
                    if other_id == identity or rival is None:
                        continue
                    for frame in frames.values():
                        region = expected_region(frame["view"], rival.surface, frame["robot"])
                        if region is not None:
                            scores.append(iou(region, frame["mask"] & ~frame["robot"]))
                ambiguous = any(score >= .25 and score >= overlap - .10 for score in scores)
            if fallback or ambiguous or (binding is None and previous is not None and overlap < .25):
                measurement = {**measurement, "found": False, "identity_ambiguous": True,
                               "status": "IDENTITY_AMBIGUOUS", "geometry_error": "same_instance_unverified"}
                frames = {}
        for name, frame in frames.items():
            frame.update(episode_id=self.episode, instance_id=identity)
            if reference is not None:
                continue
            try:
                reference = bind(self.primitives, None, name, frame["mask"], query, thing.center_xyz,
                                 thing.top, thing.step, view=frame["view"])
            except ValueError:
                continue
        geometry = {key: measurement.get(key) for key in (
            "instance_id", "label", "found", "center_xyz", "top_z", "height_m", "length_m", "width_m",
            "grasp_yaw", "long_axis_deg", "views", "camera_views", "notes", "height_guess", "support",
            "error_estimate_mm", "source_step", "geometry_error", "identity_ambiguous")}
        geometry["geometry_source"] = "hexashell"
        record = self.state.adaptive_observation(identity, geometry, frames, reference, capture)
        if record["frames"] is frames:
            record.update(episode_id=self.episode, shape=self.provider.scene.last_shape if frames else None, derived={})
            self.scene_revision += 1
            self.state.bindings = {key: value for key, value in self.state.bindings.items()
                                   if key[0] == self.episode and key[1] == capture}
        if binding is not None and frames:
            self.state.bindings[binding] = identity
        self.event("gaph_primary_evidence", instance_id=identity, version=record["version"],
                   frames=[{key: frame[key] for key in ("camera_id", "frame_id", "capture_step", "mask_id",
                           "score", "calibration_version")} for frame in frames.values()],
                   measurement=geometry, object_status=record["status"])
        return {**measurement, "state_version": record["version"]}

    def request(self, target, *, required_fields=(), optional_fields=(), reference_instance_ids=(),
                operation_id=None, expected_state_version=None, constraints=None, region_hint=None):
        identity = getattr(target, "instance_id", target)
        if not isinstance(identity, (str, int)) or not str(identity).isdigit():
            raise ValueError("Pass an instance ID from the current LocateResult")
        if isinstance(required_fields, str) or isinstance(optional_fields, str):
            raise ValueError("Geometry fields must be a sequence of field names")
        fields = [*required_fields, *optional_fields]
        if len(fields) > 16 or not all(isinstance(field, str) for field in fields):
            raise ValueError("Provide up to sixteen geometry field names")
        references = tuple(str(ref) for ref in reference_instance_ids)
        if len(references) > 4 or not all(ref.isdigit() for ref in references):
            raise ValueError("Provide up to four current instance IDs")
        if operation_id is not None and (not isinstance(operation_id, str) or len(operation_id) > 60):
            raise ValueError("operation_id must be a short string")
        if expected_state_version is not None and (type(expected_state_version) is not int or expected_state_version < 1):
            raise ValueError("expected_state_version must be a positive integer")
        if region_hint is not None:
            from .grasp_proposals import region

            region_hint = tuple(tuple(float(v) for v in row) for row in region(region_hint))
        return TaskGeometryRequest(str(identity), operation_id or f"object-{identity}", uuid4().hex[:16],
            tuple(dict.fromkeys(required_fields)), tuple(dict.fromkeys(optional_fields)), references,
            expected_state_version, dict(constraints or {}), region_hint)

    def result(self, request, status, record, **data):
        result = dict(request_id=request.request_id, operation_id=request.operation_id, episode_id=self.episode,
                      status=status, instance_id=request.instance_id, state_version=record and record["version"],
                      budget_used=dict(self.pick(request.instance_id)), **data)
        self.event("gaph_query", **result)
        if status in ("NEED_GEOMETRY_PROGRAM", "PROGRAM_REJECTED", "NEED_VIEW") or data.get("layer") == "L2":
            self.feedback.append({key: value for key, value in result.items()
                                  if key not in ("fields", "candidates", "pending_precheck_candidates",
                                                 "candidate_diagnostics")})
        return result

    def refresh(self, target, *, reason="explicit_refresh", view_request_id=None):
        request = self.request(target)
        if view_request_id is not None:
            return self.fulfill_view(request, view_request_id)
        record = self.record(request.instance_id)
        if record is not None and record["source_step"] == self.step() and record["status"] in ("PARTIAL", "VALID"):
            return self.result(request, "OK", record, measurement=record["measurement"], cache_hit=True)
        payload = self.provider.remeasure(request.instance_id)
        record = self.record(request.instance_id)
        if payload.get("identity_ambiguous"):
            status = "IDENTITY_AMBIGUOUS"
        elif payload.get("status") in ("BUDGET_EXHAUSTED", "STATE_STALE"):
            status = payload["status"]
        elif payload.get("error"):
            status = "BACKEND_ERROR"
        elif not payload.get("found"):
            status = "INSUFFICIENT_GEOMETRY"
        else:
            status = "OK"
        return self.result(request, status, record, measurement=payload, reason=reason)

    def current(self, request):
        record = self.record(request.instance_id)
        if record is None:
            return record, "IDENTITY_AMBIGUOUS"
        if request.expected_state_version is not None and record["version"] != request.expected_state_version:
            return record, "STATE_STALE"
        if record["status"] == "AMBIGUOUS":
            return record, "IDENTITY_AMBIGUOUS"
        if record["attachment"] != "FREE":
            return record, "STATE_STALE"
        age = self.step() - record["source_step"]
        if record["status"] == "STALE" or age > self.options.max_age_steps or (age and not self.options.reuse):
            if request.expected_state_version is not None or record["source_step"] == self.step():
                return record, "STATE_STALE"
            result = self.refresh(request.instance_id, reason="geometry_expired")
            record = self.record(request.instance_id)
            if result["status"] != "OK":
                return record, result["status"]
        else:
            self.event("gaph_state_reuse", instance_id=request.instance_id, version=record["version"], age_steps=age)
        return record, None if record["status"] != "LOST" else "INSUFFICIENT_GEOMETRY"

    def local_geometry(self, request, record):
        if not self.options.local or record.get("local") is not None:
            return
        pairs = associated_pairs(record["frames"], record["measurement"].get("center_xyz"))
        pick = self.pick(request.instance_id)
        if (not pairs or self.counters["roma"] >= self.options.max_roma_episode
                or pick["roma"] >= self.options.max_roma_pick or self.remaining() <= self.options.reserve_seconds):
            return
        _, first, second = pairs[0]
        self.counters["roma"] += 1
        pick["roma"] += 1
        start, version = perf_counter(), record["version"]
        snapshot = self.step(), self.scene_revision
        evidence = dict(status="unknown", reason="no_validated_local_patch", anchors=[])
        try:
            from .roma_correspondence import RoMaMatcher
            from .visible_correspondence import measure_visible_feature

            if self.matcher is None:
                self.matcher = RoMaMatcher(device=self.options.roma_device, cropped=True, align_roll=True,
                                           cached_weights_only=True)
                self.matcher.max_queries = 16
            frames = {name: {**record["frames"][name],
                      "mask": record["frames"][name]["mask"] & ~record["frames"][name]["robot"]}
                      for name in (first, second)}
            local = measure_visible_feature(self.matcher, {"kind": "point"}, [], frames)
            anchors = verify_correspondences(record["frames"], local["constraints"], record["measurement"],
                                             self.provider.host.rig.table_z)
            evidence["anchors"] = anchors
            center = local_surface_center([row["xyz_m"] for row in anchors])
            if center is not None:
                evidence.update(status="ok", reason=None, xyz_m=center.tolist())
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            evidence.update(status="backend_error", reason=type(exc).__name__)
        if (self.record(request.instance_id) is record and record["version"] == version
                and snapshot == (self.step(), self.scene_revision)):
            self.state.adaptive_local(request.instance_id, evidence)
        else:
            evidence.update(status="STATE_STALE", reason="stale_local_dependencies", anchors=[])
        self.event("gaph_roma", instance_id=request.instance_id, state_version=version, request_id=request.request_id,
                   operation_id=request.operation_id, cameras=[first, second], source_step=record["source_step"],
                   status=evidence["status"], anchor_count=len(evidence["anchors"]), reason=evidence["reason"],
                   seconds=perf_counter()-start, backend="roma_v1")

    def fields(self, request, record):
        data, dependencies = {}, {request.instance_id: record["version"]}
        measurement = record["measurement"]
        center = measurement.get("center_xyz")
        if center is not None:
            data["position"] = dict(value=center, source="hexashell", unit="m", frame="world",
                                    error_bound_mm=measurement.get("error_estimate_mm"), calibrated=False)
        length, width, height = [measurement.get(name) for name in ("length_m", "width_m", "height_m")]
        if None not in (length, width, height) and len(record["frames"]) >= 2:
            data["extents"] = dict(value=[length, width, height], unit="m", frame="world", source="hexashell_envelope")
        if measurement.get("support") == "table":
            data["support_plane"] = dict(normal=[0., 0., 1.], z_m=self.provider.host.rig.table_z,
                                         frame="world", source="public_robodojo_rig")
        local = record.get("local") or {}
        if local.get("status") == "ok":
            points = np.asarray([a["xyz_m"] for a in local["anchors"]])
            if request.region_hint is not None:
                low, high = request.region_hint
                points = points[((points >= low) & (points <= high)).all(axis=1)]
            if len(points) >= 4:
                data["local_surface"] = dict(value=np.median(points, axis=0).tolist(),
                                             source="matched_local_points", frame="world", unit="m")
                data["surface_points"] = dict(value=points[:8].tolist(), count=len(points), frame="world", unit="m")
                for field, fit in (("surface_normal", "plane"), ("axis", "axis")):
                    direction = fit_direction(points, fit)
                    if direction is not None:
                        data[field] = dict(value=direction.tolist(), frame="world", source="matched_local_points")
        data.update(record.get("derived", {}).get(request.region_hint, {}))
        if "surface_points" in data and "local_surface" not in data:
            evidence = data["surface_points"]
            local_center = local_surface_center(evidence["value"])
            if local_center is not None:
                data["local_surface"] = dict(value=local_center.tolist(), source=evidence["source"], frame="world",
                                             unit="m", evidence_id=evidence["evidence_id"], layer=evidence["layer"])
        wants_relation = "relative_position" in (*request.required_fields, *request.optional_fields)
        if wants_relation and request.reference_instance_ids and center is not None:
            offsets = {}
            versions = {}
            for other in request.reference_instance_ids:
                related = self.record(other)
                if (not related or related["status"] != "VALID" or related["attachment"] != "FREE"
                        or self.step()-related["source_step"] > self.options.max_age_steps
                        or related["measurement"].get("center_xyz") is None):
                    break
                offsets[other] = np.subtract(center, related["measurement"]["center_xyz"]).tolist()
                versions[other] = related["version"]
            else:
                data["relative_position"] = dict(value=offsets, frame="world", unit="m")
                dependencies.update(versions)
        return data, dependencies

    def task_geometry(self, target, *, required_fields=("position",), optional_fields=(),
                      reference_instance_ids=(), operation_id=None, expected_state_version=None, region_hint=None):
        request = self.request(target, required_fields=required_fields, optional_fields=optional_fields,
            reference_instance_ids=reference_instance_ids, operation_id=operation_id,
            expected_state_version=expected_state_version, region_hint=region_hint)
        unknown = set(request.required_fields) - PRIMARY_FIELDS - DERIVED_FIELDS
        if unknown:
            return self.result(request, "INSUFFICIENT_GEOMETRY", None, missing_fields=sorted(unknown),
                               reason="unsupported_field")
        if "relative_position" in request.required_fields and not request.reference_instance_ids:
            return self.result(request, "INSUFFICIENT_GEOMETRY", None, missing_fields=["relative_position"],
                               reason="reference_instance_required")
        record, issue = self.current(request)
        if issue:
            return self.result(request, issue, record, missing_fields=list(request.required_fields))
        data, deps = self.fields(request, record)
        missing = set(request.required_fields) - data.keys()
        if missing & (GEOMETRY_GAPS - {"region_3d"}):
            self.local_geometry(request, record)
            data, deps = self.fields(request, record)
            missing = set(request.required_fields) - data.keys()
        selected = {name: data[name] for name in (*request.required_fields, *request.optional_fields) if name in data}
        if not missing:
            layer = max((field.get("layer", "L0") for field in selected.values()), default="L0")
            return self.result(request, "OK", record, fields=selected, dependency_versions=deps, layer=layer)
        if missing == {"relative_position"}:
            return self.result(request, "STATE_STALE", record, missing_fields=sorted(missing),
                               dependency_versions=deps, reason="reference_needs_current_observation")
        return self.escalate(request, record, missing, fields=selected, dependency_versions=deps)

    def proposals(self, target, *, top_k=5, constraints=None, operation_id=None, expected_state_version=None,
                  recover_from=None):
        constraint_keys = {"arm", "pitch", "yaw", "roll", "target_region", "avoid_regions", "min_clearance_m",
                           "require_local_geometry"}
        if constraints is not None and (not isinstance(constraints, dict) or set(constraints) - constraint_keys):
            raise ValueError("Unsupported grasp constraint")
        if constraints and (constraints.get("arm", "left") not in kin.ARMS
                            or len(constraints.get("avoid_regions", ())) > 8):
            raise ValueError("Invalid arm or avoidance regions")
        if type(top_k) is not int or not 1 <= top_k <= self.options.max_top_k:
            raise ValueError(f"top_k must be between 1 and {self.options.max_top_k}")
        request = self.request(target, operation_id=operation_id, expected_state_version=expected_state_version,
                               constraints=constraints)
        empty = dict(candidates=[], pending_precheck_candidates=[], candidate_diagnostics=[], rejection_summary={})
        recovery = self.contact_failures.get(request.instance_id)
        if recover_from is None and recovery is not None:
            recover_from = recovery["candidate_id"]
        request = replace(request, recover_from=recover_from, top_k=top_k)
        if recover_from is not None:
            if not isinstance(recover_from, str):
                raise ValueError("recover_from must be a failed candidate ID")
            if recovery is None or recovery["candidate_id"] != recover_from:
                return self.result(request, "NO_FEASIBLE_GRASP", self.record(request.instance_id),
                                   reason="no_matching_coarse_contact_failure", **empty)
            self.released_recoveries.pop(request.instance_id, None)
            if self.provider.host.driver.squeezing(recovery["arm"]):
                return self.result(request, "STATE_STALE", self.record(request.instance_id),
                                   reason="open_failed_gripper_before_recovery", **empty)
        record, issue = self.current(request)
        if issue:
            return self.result(request, issue, record, **empty)
        if recovery and record["source_step"] <= recovery["failed_step"]:
            return self.result(request, "STATE_STALE", record, reason="fresh_post_contact_observation_required",
                               **empty)
        if self.pick(request.instance_id)["attempt"] >= self.options.max_attempts:
            return self.result(request, "BUDGET_EXHAUSTED", record, reason="grasp_attempts", **empty)
        if self.robo.state().truncated:
            return self.result(request, "BUDGET_EXHAUSTED", record, reason="motion_budget", **empty)
        selection = self.sample(request, record)
        missing = set(selection["missing"])
        refinement = None if recovery else self.pregrasp_geometry_gap(selection["feasible"], record, request)
        recoverable_contact = (recovery is not None
                               and selection["status"] in ("OK", "NEEDS_NATIVE_PRECHECK", "INSUFFICIENT_GEOMETRY")
                               and missing <= GEOMETRY_GAPS and not self.contact_alternatives(selection, recovery))
        if refinement or recoverable_contact or selection["status"] == "INSUFFICIENT_GEOMETRY" and missing & GEOMETRY_GAPS:
            self.local_geometry(request, record)
            selection = self.sample(request, record)
        choices = self.contact_alternatives(selection, recovery) if recovery else [
            *selection["feasible"], *selection["deferred"]]
        options = diverse(choices, top_k, self.moves)
        if top_k > 1 and len(options) == top_k and not any(
                any(key in item for key in PROGRAM_CANDIDATE_EVIDENCE) for item in options):
            alternatives = [item for item in choices if any(key in item for key in PROGRAM_CANDIDATE_EVIDENCE)]
            if alternatives:
                with_alternative = diverse([*options[:-1], *alternatives], top_k, self.moves)
                if len(with_alternative) == top_k:
                    options = with_alternative
        program_layers = {field["evidence_id"]: field["layer"]
                          for field in record.get("derived", {}).get(None, {}).values()}
        for index, item in enumerate(options):
            existing = self.candidates.get(item["candidate_id"])
            if (existing and existing["candidate_status"] == "READY"
                    and existing["robot_revision"] == self.step() and existing["scene_revision"] == self.scene_revision):
                options[index] = existing
                continue
            program_refs = [item[key] for key in PROGRAM_CANDIDATE_EVIDENCE if key in item]
            source = "hexashell+agp" if program_refs else "hexashell+roma" if item.get("local_geometry") else "hexashell"
            layer = max((program_layers[ref] for ref in program_refs), default="L0")
            item.update(scene_revision=self.scene_revision, robot_revision=self.step(), geometry_source=source,
                        layer=layer,
                        evidence_refs=[f"{frame['frame_id']}:{frame['mask_id']}" for frame in record["frames"].values()])
            item["evidence_refs"].extend(program_refs)
            self.candidates[item["candidate_id"]] = dict(item)
        while len(self.candidates) > 48:
            removed, _ = self.candidates.popitem(last=False)
            self.moves.get(removed, {}).pop("frames", None)
        self.event("gaph_candidate_details", request_id=request.request_id, operation_id=request.operation_id,
                   instance_id=request.instance_id, candidates=options, raw_samples=selection["raw_samples"],
                   expensive_checks=selection["expensive_checks"], planning_seconds=selection.get("planning_seconds"),
                   program_axis=selection.get("program_axis"), program_contact=selection.get("program_contact"))
        public = [{name: candidate[name] for name in ("candidate_id", "arm", "angles_deg", "pregrasp_xyz",
                   "contact_xyz", "executable", "candidate_status", "rank_score", "checks", "state_version",
                   "geometry_source", "layer")}
                  for candidate in options]
        diagnostics = selection["diagnostics"][:top_k]
        if not options and not diagnostics and selection["status"] in ("CHECK_UNAVAILABLE", "INSUFFICIENT_GEOMETRY"):
            diagnostics = [dict(candidate_status="DIAGNOSTIC_ONLY", executable=False,
                                reason=selection["status"], missing_fields=selection["missing"])]
        ready = [candidate for candidate in public if candidate["executable"]]
        pending = [candidate for candidate in public if candidate["candidate_status"] == "NEEDS_NATIVE_PRECHECK"]
        summary = dict(candidates=ready, pending_precheck_candidates=pending, candidate_diagnostics=diagnostics,
                       rejection_summary=selection["rejection_summary"])
        if options:
            status = "OK" if ready else "NEEDS_NATIVE_PRECHECK"
            refinement = None if recovery else self.pregrasp_geometry_gap(options, record, request)
            if refinement and (self.options.online or self.registry):
                self.event("gaph_pregrasp_geometry_gap", instance_id=request.instance_id, request_id=request.request_id,
                           **refinement)
                await_geometry = {**empty, "pending_precheck_candidates": pending}
                response = self.escalate(request, record, set(refinement["fields"]), refinement=refinement,
                                         fallback_candidates=ready, **await_geometry)
                if response["status"] in ("NEED_GEOMETRY_PROGRAM", "NEED_VIEW", "OK", "NEEDS_NATIVE_PRECHECK"):
                    return response
                summary.update(refinement=refinement, refinement_status=response["status"])
            return self.result(request, status, record, **summary, layer=max(item["layer"] for item in public))
        if recovery and selection["status"] in ("OK", "NEEDS_NATIVE_PRECHECK", "NO_FEASIBLE_GRASP",
                                                 "INSUFFICIENT_GEOMETRY"):
            if selection["missing"] == ["free_gripper"]:
                return self.result(request, "NO_FEASIBLE_GRASP", record, missing_fields=selection["missing"],
                                   reason="free_gripper", **summary)
            summary["failed_contact"] = recovery
            missing = set(selection["missing"]) - GEOMETRY_GAPS
            if missing:
                self.event("gaph_recovery_geometry_blocked", request_id=request.request_id,
                           instance_id=request.instance_id, failed_candidate_id=recover_from,
                           missing_fields=sorted(missing))
                return self.escalate(request, record, missing, **summary)
            if "contact_center" in record.get("derived", {}).get(None, {}):
                return self.result(request, "NO_FEASIBLE_GRASP", record, reason="no_supported_alternate_contact",
                                   **summary)
            missing = {"contact_center"}
            length, width = (record["measurement"].get(key) for key in ("length_m", "width_m"))
            if length is not None and width is not None and 0 < width <= length / 1.5:
                missing.add("axis")
            return self.escalate(request, record, missing, **summary)
        if selection["status"] != "INSUFFICIENT_GEOMETRY":
            status = selection["status"] if selection["status"] != "OK" else "NO_FEASIBLE_GRASP"
            return self.result(request, status, record, **summary)
        return self.escalate(request, record, set(selection["missing"]), **summary)

    @staticmethod
    def pregrasp_geometry_gap(candidates, record, request):
        ready = [item for item in candidates if item["candidate_status"] == "READY"]
        if not ready or any(item.get("geometry_grade") != "COARSE_HYPOTHESIS"
                            or item.get("geometry_contact_evidence_id") for item in ready):
            return None
        uncertainty = record["measurement"].get("error_estimate_mm")
        if uncertainty is None or not np.isfinite(uncertainty) or uncertainty <= 0:
            return None
        best_margin = max(min(item["sweep_clearance_m"],
                              item["jaw_clearance_m"] - item["required_clearance_m"]) for item in ready)
        if best_margin * 1000 > 2 * uncertainty:
            return None
        derived = record.get("derived", {}).get(None, {})
        fields = {"contact_center"}
        length, width = (record["measurement"].get(key) for key in ("length_m", "width_m"))
        if "yaw" not in request.constraints and length is not None and width is not None and 0 < width <= length / 1.5:
            fields.add("axis")
        fields -= derived.keys()
        if not fields:
            return None
        return dict(reason="coarse_contact_low_margin", fields=sorted(fields), ready_count=len(ready),
                    best_margin_mm=best_margin * 1000, estimated_error_mm=uncertainty)

    @staticmethod
    def contact_alternatives(selection, recovery):
        alternatives = []
        old_angles = recovery.get("angles_deg")
        old_axis = None if old_angles is None else kin.orientation(*old_angles)[:, 1]
        for item in (*selection["feasible"], *selection["deferred"]):
            supported_position = item.get("geometry_contact_evidence_id") or (
                item.get("local_geometry") and not any(item.get("contact_offset_xy_m", ())))
            different_position = np.linalg.norm(np.subtract(item["contact_xyz"], recovery["contact_xyz"])) > .003
            changed_orientation = (old_axis is not None and item.get("geometry_axis_evidence_id")
                and abs(kin.orientation(*item["angles_deg"])[:, 1] @ old_axis) < np.cos(np.deg2rad(15.)))
            if supported_position and different_position or changed_orientation:
                alternatives.append(item)
        return alternatives

    def proposal_key(self, request, record):
        return (request.instance_id, record["version"], self.scene_revision, self.step(),
                program_hash(request.constraints))

    def sample(self, request, record):
        key = self.proposal_key(request, record)
        if key not in self.proposal_cache:
            try:
                self.proposal_cache[key] = sample_proposals(
                    self.robo, self.provider, request.instance_id, record, self.options, request.constraints)
            except (RuntimeError, OSError) as exc:
                return dict(status="CHECK_UNAVAILABLE", feasible=[], deferred=[], diagnostics=[],
                            missing=["native_motion_check"],
                            raw_samples=0, expensive_checks=0, rejection_summary={type(exc).__name__: 1})
            if len(self.proposal_cache) > 16:
                self.proposal_cache.popitem(last=False)
        else:
            self.event("gaph_candidate_cache_hit", instance_id=request.instance_id, request_id=request.request_id)
        return self.proposal_cache[key]

    def escalate(self, request, record, missing, **data):
        pairs = associated_pairs(record["frames"], record["measurement"].get("center_xyz"))
        pick = self.pick(request.instance_id)
        resume = None
        for prior_id, pending in self.requests.items():
            ticket = self.view_requests.get(pending.get("waiting_view"))
            if ticket is None or ticket.get("resume_version") != record["version"]:
                continue
            previous = pending["request"]
            if request.same_operation_query(previous):
                resume = prior_id
                break
        # Coarse regions and headings can use the associated silhouettes already
        # present in the snapshot.
        view = None if pairs and (resume or missing <= {"region_3d", "axis", "contact_center"}) else (
            self.suggest_view(request, record, missing))
        if view is not None:
            return self.result(request, "NEED_VIEW", record, missing_fields=sorted(missing), view_suggestion=view, **data)
        needed = set(missing & FIELDS)
        if missing & {"local_surface", "jaw_contact_clearance"}:
            needed.update(("surface_points", "axis"))
        needed = sorted(needed)
        if not needed or not pairs:
            return self.result(request, "INSUFFICIENT_GEOMETRY", record, missing_fields=sorted(missing), **data)
        if self.registry and not pick["recipe"]:
            for recipe in self.registry:
                expected = list(recipe["program"]["outputs"])
                if (set(expected) <= set(needed) and len(record["frames"]) >= recipe.get("min_views", 2)
                        and (request.recover_from is not None or not recipe.get("recovery_only", False))):
                    pick["recipe"] += 1
                    report = self.execute_program(request, record, recipe["program"], needed, "L1", recipe["id"])
                    if report["status"] == "NEED_VIEW":
                        view = self.suggest_view(request, record, set(report["missing_fields"]))
                        if view is not None:
                            return self.result(request, "NEED_VIEW", record, missing_fields=report["missing_fields"],
                                               view_suggestion=view, reason=report["reason"], layer="L1", **data)
                    if report["fields"]:
                        return self.retry(request, record)
                    break
        if not self.options.online:
            return self.result(request, "INSUFFICIENT_GEOMETRY", record, missing_fields=sorted(missing), **data)
        prior = next((p for p in reversed(tuple(self.requests.values()))
                      if p["version"] == record["version"] and request.same_operation_query(p["request"])
                      and set(p["needed"]) <= set(needed)), None)
        if prior and not prior.get("closed"):
            return {**prior["result"], "state_version": record["version"], "program_fields": prior["needed"],
                    "budget_used": dict(self.pick(request.instance_id)), "missing_fields": sorted(missing),
                    "submissions_remaining": self.options.max_submissions-self.pick(request.instance_id)["submissions"],
                    **data}
        if (not self.online_available() or pick["submissions"] >= self.options.max_submissions
                or resume is None and (pick["online_trigger"]
                                      or self.counters["online_trigger"] >= self.options.max_online_episode)):
            return self.result(request, "BUDGET_EXHAUSTED", record, missing_fields=sorted(missing),
                               reason="online_search_limit", **data)
        lineage = {}
        if resume is None:
            pick["online_trigger"] += 1
            self.counters["online_trigger"] += 1
        else:
            self.requests[resume].pop("waiting_view")
            lineage["continued_from"] = resume
        anchors = len((record.get("local") or {}).get("anchors", []))
        result = self.result(request, "NEED_GEOMETRY_PROGRAM", record, missing_fields=sorted(missing),
            program_fields=needed, cameras=list(record["frames"]), layer="L2",
            observation_refs=[f"{f['frame_id']}:{f['mask_id']}" for f in record["frames"].values()],
            frame_step=record["source_step"], active_view_attempts=pick["view"],
            validated_anchor_count=anchors, available_point_sources=["outline", "anchors"] if anchors else ["outline"],
            submission_tool="robo.run_geometry_program(request_id, program)",
            submissions_remaining=self.options.max_submissions-pick["submissions"], **lineage, **data)
        self.requests[request.request_id] = dict(request=request, version=record["version"], needed=needed,
                                                 result=result, hashes=set(), closed=False)
        self.next_repair = request
        return result

    def retry(self, request, record):
        if request.required_fields:
            result = self.task_geometry(request.instance_id, required_fields=request.required_fields,
                optional_fields=request.optional_fields, reference_instance_ids=request.reference_instance_ids,
                operation_id=request.operation_id, expected_state_version=record["version"], region_hint=request.region_hint)
        else:
            result = self.proposals(request.instance_id, top_k=request.top_k,
                constraints=request.constraints, operation_id=request.operation_id,
                expected_state_version=record["version"], recover_from=request.recover_from)
        return result

    def execute_program(self, request, record, program, needed, layer, recipe_id=None):
        started = monotonic()
        version, scene, native_step = record["version"], self.scene_revision, self.step()
        snapshot = dict(scope=[self.episode, request.instance_id, version, request.request_id],
                        frames=record["frames"], measurement=record["measurement"],
                        anchors=(record.get("local") or {}).get("anchors", ()), region_hint=request.region_hint)
        deadline = started + min(self.options.max_program_seconds, max(0., self.remaining()))
        if layer == "L2":
            deadline = min(deadline, started + self.online_seconds - self.online_elapsed)
        report = run_program(program, snapshot, needed, deadline=deadline, max_steps=self.options.max_program_steps)
        if (self.record(request.instance_id) is not record or record["version"] != version
                or scene != self.scene_revision or native_step != self.step()):
            report.update(status="REJECTED", reason="stale_program_dependencies", fields={}, missing_fields=sorted(needed))
        if report["fields"]:
            derived = record.get("derived", {})
            scope = derived.get(request.region_hint, {})
            novel = {name: {**value, "layer": layer} for name, value in report["fields"].items() if name not in scope}
            preview = None
            recovery_fields = novel.keys() & {"contact_center", "axis"}
            if request.recover_from and recovery_fields:
                prospective = {**record, "version": version+1,
                               "derived": {**derived, request.region_hint: {**scope, **novel}}}
                recovery = self.contact_failures[request.instance_id]
                try:
                    proposed = sample_proposals(self.robo, self.provider, request.instance_id, prospective,
                                                self.options, request.constraints)
                except (RuntimeError, OSError) as exc:
                    proposed = dict(feasible=[], deferred=[], status=type(exc).__name__)
                provenance_keys = {"axis": "geometry_axis_evidence_id", "contact_center": "geometry_contact_evidence_id"}
                evidence = {provenance_keys[name]: novel[name]["evidence_id"] for name in recovery_fields}
                useful = [item for item in self.contact_alternatives(proposed, recovery)
                          if any(item.get(key) == value for key, value in evidence.items())]
                report["contact_precheck"] = proposed.get("program_contact") or proposed.get("program_axis") or {
                    "status": proposed["status"]}
                if useful:
                    preview = proposed
                else:
                    for name in recovery_fields:
                        novel.pop(name)
                    report["reason"] = "no_supported_alternate_contact"
                if (self.record(request.instance_id) is not record or record["version"] != version
                        or self.scene_revision != scene or self.step() != native_step):
                    novel = {}
                    report["reason"] = "stale_program_dependencies"
                elif monotonic() >= deadline:
                    novel = {}
                    report["reason"] = "program_deadline"
                if report["reason"]:
                    report["fields"] = novel
                    report["missing_fields"] = sorted(set(needed) - novel.keys())
                    report["status"] = ("TIMEOUT" if report["reason"] == "program_deadline" else
                                        "PARTIAL" if novel else "REJECTED")
            # Keep stronger existing fields. Only independently validated new fields enter ObjectState.
            if novel:
                record.setdefault("derived", {})[request.region_hint] = {**scope, **novel}
                record["version"] += 1
                if preview is not None:
                    self.proposal_cache[self.proposal_key(request, record)] = preview
                    if len(self.proposal_cache) > 16:
                        self.proposal_cache.popitem(last=False)
            elif report["fields"]:
                report.update(status="PARTIAL", reason="no_new_evidence")
        report["seconds"] = monotonic() - started
        if layer == "L2":
            self.online_elapsed += report["seconds"]
        self.event("gaph_geometry_program", request_id=request.request_id, operation_id=request.operation_id,
                   instance_id=request.instance_id, input_version=version, output_version=record["version"],
                   layer=layer, recipe_id=recipe_id, registry_hash=self.registry_hash, program=program, **report)
        return report

    def run_geometry_program(self, request_id, program):
        if not self.options.online or not isinstance(request_id, str) or request_id not in self.requests:
            return dict(status="PROGRAM_REJECTED", reason="no_pending_online_request")
        pending = self.requests[request_id]
        request = pending["request"]
        pick = self.pick(request.instance_id)
        record = self.record(request.instance_id)
        if pending["closed"] or not record or record["version"] != pending["version"] or record["status"] == "STALE":
            return self.result(request, "STATE_STALE", record, reason="obsolete_program_request")
        if pick["submissions"] >= self.options.max_submissions or not self.online_available():
            pending["closed"] = True
            return self.result(request, "BUDGET_EXHAUSTED", record, reason="program_budget")
        pick["submissions"] += 1
        self.next_repair = None
        try:
            parse_program(program, pending["needed"], self.options.max_program_steps)
            digest = program_hash(program)
        except ProgramRejected as exc:
            if pick["submissions"] < self.options.max_submissions:
                self.next_repair = request
            else:
                pending["closed"] = True
            self.event("gaph_program_rejected", request_id=request_id, operation_id=request.operation_id,
                       instance_id=request.instance_id, input_version=record["version"], layer="L2",
                       reason=str(exc), submission=pick["submissions"])
            return self.result(request, "PROGRAM_REJECTED", record, reason=str(exc), layer="L2",
                               submissions_remaining=self.options.max_submissions-pick["submissions"])
        if digest in pending["hashes"]:
            return self.result(request, "PROGRAM_REJECTED", record, reason="duplicate_program")
        pending["hashes"].add(digest)
        execution = self.execute_program(request, record, program, pending["needed"], "L2")
        public = {key: execution[key] for key in ("reason", "missing_fields", "program_hash")}
        if "contact_precheck" in execution:
            public["contact_precheck"] = execution["contact_precheck"]
        public["node_status"] = [(n["node"], n["status"], n["support_count"]) for n in execution["trace"]]
        public["fields"] = {name: {key: value[key] for key in ("evidence_id", "grade", "point_count")}
                            for name, value in execution["fields"].items()}
        if execution["status"] == "NEED_VIEW":
            view = self.suggest_view(request, record, set(execution["missing_fields"]))
            if view is not None:
                pending.update(closed=True, waiting_view=view["view_request_id"])
                self.view_requests[view["view_request_id"]]["online"] = True
                return self.result(request, "NEED_VIEW", record, view_suggestion=view, layer="L2", **public)
            public["reason"] = "program_view_unavailable"
        if execution["fields"]:
            pending.update(version=record["version"], needed=execution["missing_fields"],
                           closed=not execution["missing_fields"] or pick["submissions"] >= self.options.max_submissions)
            if not pending["closed"]:
                self.next_repair = request
            public["query_result"] = self.retry(request, record)
        elif pick["submissions"] < self.options.max_submissions:
            self.next_repair = request
        else:
            pending["closed"] = True
            if pending["result"].get("fallback_candidates"):
                public["query_result"] = self.retry(request, record)
        status = execution["status"]
        if status == "NEED_VIEW":
            status = "PARTIAL" if execution["fields"] else "INSUFFICIENT_GEOMETRY"
        elif status == "REJECTED":
            status = "PROGRAM_REJECTED"
        return self.result(request, status, record, **public, layer="L2",
                           submissions_remaining=self.options.max_submissions-pick["submissions"])

    def suggest_view(self, request, record, missing):
        if not self.options.active_view or not record["frames"] or missing == {"relative_position"}:
            return None
        pick = self.pick(request.instance_id)
        existing = [ticket for ticket in self.view_requests.values() if ticket["identity"] == request.instance_id]
        for ticket in existing:
            if ticket["version"] == record["version"] and ticket["stage"] == "issued" and ticket["step"] == self.step():
                return ticket["public"]
        if pick["view"] >= self.options.max_view_pick or self.counters["view"] >= self.options.max_view_episode:
            return None
        view_key = (request.instance_id, record["version"], self.scene_revision, self.step())
        if view_key in self.view_rejections:
            return None
        started = perf_counter()
        excluded = {ticket["pose"]["arm"] for ticket in existing}
        pose = self.provider.targeted_view(request.instance_id, record.get("shape"), exclude=excluded)
        if pose is None:
            self.view_rejections.add(view_key)
            return None
        clearance = self.provider.grasp_clearance(request.instance_id, record["measurement"].get("error_estimate_mm"))
        angles = [pose[key] for key in ("pitch", "yaw", "roll")]
        path, reason = native_leg(self.robo.state(), self.robo.state(0), pose["arm"], pose["xyz"],
                                  angles, "auto", clearance)
        if reason is not None:
            self.view_rejections.add(view_key)
            self.event("gaph_view_unavailable", instance_id=request.instance_id, reason=reason,
                       seconds=perf_counter()-started)
            return None
        ticket_id = uuid4().hex[:16]
        state = self.robo.state().arm(pose["arm"])
        distance = float(np.linalg.norm(np.subtract(state.tcp_pos, pose["xyz"])))
        quality = self.view_quality(record)
        contact = "contact_center" in missing
        public = dict(view_request_id=ticket_id, target_instance=request.instance_id,
                      target_state_version=record["version"], missing_fields=sorted(missing),
                      reason="insufficient_contact_observation" if contact else "insufficient_geometry",
                      desired_view_property=("unoccluded view of the target's graspable section with parallax"
                                             if contact else "unoccluded wrist view with useful parallax"),
                      prior_quality=quality, tcp_distance_m=distance,
                      progress_criterion="more associated views, stronger usable parallax or lower estimated error",
                      remaining_views=self.options.max_view_pick-pick["view"]-1,
                      pose={**pose, "path": path})
        pick["view"] += 1
        self.counters["view"] += 1
        self.view_requests[ticket_id] = dict(identity=request.instance_id, version=record["version"], step=self.step(),
            revision=self.scene_revision, pose=pose, public=public, quality=quality, stage="issued")
        if request.recover_from is not None:
            self.view_requests[ticket_id]["recovery_request"] = request
        self.event("gaph_view_requested", request_id=request.request_id, operation_id=request.operation_id,
                   seconds=perf_counter()-started, **public)
        return public

    @staticmethod
    def view_quality(record):
        pairs = associated_pairs(record["frames"], record["measurement"].get("center_xyz"))
        parallax = float(np.rad2deg(np.arcsin(min(1., pairs[0][0])))) if pairs else None
        return dict(associated_views=len(record["frames"]),
                    error_estimate_mm=record["measurement"].get("error_estimate_mm"),
                    best_parallax_deg=parallax,
                    anchors=len((record.get("local") or {}).get("anchors", [])))

    def move_grasp_view(self, view_request_id):
        ticket = self.view_requests.get(view_request_id)
        if (ticket is None or ticket["stage"] != "issued" or ticket["step"] != self.step()
                or ticket["revision"] != self.scene_revision
                or self.record(ticket["identity"])["version"] != ticket["version"]):
            return dict(status="STATE_STALE", reason="obsolete_view_request")
        pose = ticket["pose"]
        record = self.record(ticket["identity"])
        if ticket.get("online") and not self.online_available():
            ticket["stage"] = "attempted"
            return dict(status="BUDGET_EXHAUSTED", reason="online_view_budget")
        clearance = self.provider.grasp_clearance(ticket["identity"], record["measurement"].get("error_estimate_mm"))
        ticket["stage"] = "attempted"
        started = monotonic()
        outcome = self.move_leg(pose["arm"], pose["xyz"], [pose[k] for k in ("pitch", "yaw", "roll")],
                                ticket["public"]["pose"]["path"], clearance, self.robo.OPEN)
        if ticket.get("online"):
            self.online_elapsed += monotonic() - started
        if outcome["status"] == "OK" and self.step() > ticket["step"]:
            ticket.update(stage="moved", capture_step=self.step())
        self.event("gaph_view_moved", view_request_id=view_request_id, **outcome)
        return outcome

    def fulfill_view(self, request, ticket_id):
        ticket, record = self.view_requests.get(ticket_id), self.record(request.instance_id)
        if (not ticket or ticket["identity"] != request.instance_id or ticket["stage"] != "moved"
                or self.step() != ticket["capture_step"] or record["version"] != ticket["version"]):
            return self.result(request, "STATE_STALE", record, reason="no_matching_view_capture")
        ticket["stage"] = "refreshed"
        started = monotonic()
        result = self.refresh(request.instance_id, reason="view_request_fulfillment")
        if ticket.get("online"):
            self.online_elapsed += monotonic() - started
        updated = self.record(request.instance_id)
        observed = result["status"] == "OK" and updated["source_step"] == self.step()
        before, after = ticket["quality"], self.view_quality(updated)
        previous_error, current_error = before["error_estimate_mm"], after["error_estimate_mm"]
        prior_parallax, current_parallax = before["best_parallax_deg"], after["best_parallax_deg"]
        better_parallax = current_parallax is not None and (
            prior_parallax is None or current_parallax >= prior_parallax + 5.)
        gain = observed and (after["associated_views"] > before["associated_views"] or
            better_parallax or
            (previous_error is not None and current_error is not None and current_error + .5 < previous_error))
        if gain:
            ticket["resume_version"] = updated["version"]
        self.event("gaph_view_outcome", instance_id=request.instance_id, view_request_id=ticket_id,
                   fulfilled=observed, information_gain=gain, before=before, after=after)
        result = {**result, "view_request_id": ticket_id, "fulfilled": observed, "information_gain": gain}
        if observed and ticket.get("recovery_request") is not None:
            result["query_result"] = self.retry(ticket["recovery_request"], updated)
            self.recovery_feedback(result["query_result"])
        return result

    def move_leg(self, arm, xyz, angles, path, clearance, command, *, closing=False):
        started = perf_counter()
        taken, reason = native_leg(self.robo.state(), self.robo.state(0), arm, xyz, angles, path, clearance,
                                   closing=closing)
        if reason:
            return dict(status="NO_FEASIBLE_GRASP", reason=reason, planning_seconds=perf_counter()-started)
        params = dict(arm=arm, xyz=list(xyz), gripper=command, path=taken, allow_half_turn=False,
                      **dict(zip(("pitch", "yaw", "roll"), angles, strict=True)))
        previous = getattr(self.primitives, "grasp_path_check", None)
        self.primitives.grasp_path_check = lambda side, joints, ways: clearance.path_clearance(
            side, joints, ways, closing=closing)
        self.controlled = True
        try:
            result = self.robo._stateful("move_pose", params, lambda value: self.robo._move(arm, xyz, value))
        finally:
            self.controlled = False
            if previous is None:
                del self.primitives.grasp_path_check
            else:
                self.primitives.grasp_path_check = previous
        reached = result.reached and not result.blocked and not result.truncated and not result.note
        if not reached and result.steps_used:
            self.invalidate("unexpected_motion_outcome")
        return dict(status="OK" if reached else "MOTION_FAILED", move=asdict(result),
                    seconds=perf_counter()-started)

    def candidate_current(self, candidate, record):
        return (record is not None and record["version"] == candidate["state_version"]
                and record["status"] in ("VALID", "PARTIAL")
                and candidate["scene_revision"] == self.scene_revision
                and self.step() - record["source_step"] <= self.options.max_age_steps)

    def validate_candidate(self, candidate_id):
        candidate = self.candidates.get(candidate_id)
        if candidate is None or not self.candidate_current(candidate, self.record(candidate["instance_id"])):
            return dict(status="STATE_STALE", reason="candidate_dependencies_changed")
        status = candidate["candidate_status"]
        if status in ("DIAGNOSTIC_ONLY", "REJECTED"):
            return dict(status="CHECK_UNAVAILABLE" if status == "DIAGNOSTIC_ONLY" else "NO_FEASIBLE_GRASP",
                        candidate_status=status, executable=False, reason=candidate.get("precheck_reason"))
        step = self.step()
        if status == "READY" and candidate["robot_revision"] == step:
            return dict(status="OK", candidate_status="READY", executable=True)
        pick = self.pick(candidate["instance_id"])
        if pick["precheck"] >= self.options.max_attempts or self.robo.state().truncated:
            return dict(status="BUDGET_EXHAUSTED", reason="native_prechecks")
        pick["precheck"] += 1
        record = self.record(candidate["instance_id"])
        version = record["version"]
        try:
            status, report = precheck_candidate(self.robo, self.provider, candidate, record["measurement"])
        except (RuntimeError, OSError):
            status, report = "DIAGNOSTIC_ONLY", {"reason": "native_motion_check_unavailable"}
        if (self.step() != step or self.record(candidate["instance_id"]) is not record
                or self.candidates.get(candidate_id) is not candidate or not self.candidate_current(candidate, record)):
            return dict(status="STATE_STALE", reason="candidate_dependencies_changed")
        ready = status == "READY"
        candidate.update(candidate_status=status, executable=ready, robot_revision=step,
                         precheck_reason=report.get("reason"))
        if ready:
            candidate.update(report)
        else:
            self.moves[candidate_id] = dict(stage="failed", step=step)
        checks = candidate["checks"] = dict(candidate["checks"])
        checks.update(native_ik="PASS" if ready else "UNKNOWN", native_path="PASS" if ready else "UNKNOWN",
                      measured_scene_clearance="PASS" if ready else "UNKNOWN")
        result = dict(status={"READY": "OK", "REJECTED": "NO_FEASIBLE_GRASP",
                              "DIAGNOSTIC_ONLY": "CHECK_UNAVAILABLE"}[status],
                      candidate_status=status, executable=ready, reason=report.get("reason"), checks=checks)
        self.event("gaph_candidate_precheck", candidate_id=candidate_id, instance_id=candidate["instance_id"],
                   state_version=version, robot_revision=step, **result)
        return result

    def grasp_motion(self, candidate_id, stage):
        if stage not in ("pregrasp", "approach", "close", "lift"):
            raise ValueError("stage must be pregrasp, approach, close or lift")
        candidate = self.candidates.get(candidate_id)
        if candidate is None:
            return dict(status="STATE_STALE", reason="unknown_candidate")
        identity, arm = candidate["instance_id"], candidate["arm"]
        record = self.record(identity)
        progress = self.moves.get(candidate_id)
        if stage == "lift":
            pending = self.pending_lift.get(arm)
            if pending is None or pending["candidate_id"] != candidate_id or pending["step"] != self.step():
                return dict(status="STATE_STALE", reason="no_current_bound_close")
            clearance = self.provider.grasp_clearance(identity, record["measurement"].get("error_estimate_mm"))
            clearance.solids = [(solid, points) for solid, points in clearance.solids if str(solid.id) != identity]
            xyz = list(pending["start"].tcp_pos)
            xyz[2] += SHORT_LIFT_M
            with capture_lift_frames(self.primitives, arm, pending["frames"]):
                result = self.move_leg(arm, xyz, candidate["angles_deg"], "line", clearance, self.robo.KEEP)
            pending.update(lift=result["status"] == "OK", step=self.step())
        else:
            if not self.candidate_current(candidate, record):
                return dict(status="STATE_STALE", reason="candidate_dependencies_changed")
            if candidate["candidate_status"] != "READY":
                return dict(status=candidate["candidate_status"], executable=False, reason="candidate_not_ready")
            expected = {"pregrasp": None, "approach": "pregrasp", "close": "approach"}[stage]
            if (progress and progress["step"] != self.step()
                    or (progress["stage"] if progress else None) != expected):
                return dict(status="STATE_STALE", reason="grasp_stage_order_or_robot_changed")
            if arm in self.pending_lift:
                return dict(status="STATE_STALE", reason="pending_lift_verification")
            if stage == "pregrasp":
                check = self.validate_candidate(candidate_id)
                if check["status"] != "OK":
                    return check
                pick = self.pick(identity)
                if pick["attempt"] >= self.options.max_attempts:
                    return dict(status="BUDGET_EXHAUSTED", reason="grasp_attempts")
                pick["attempt"] += 1
            clearance = self.provider.grasp_clearance(identity, record["measurement"].get("error_estimate_mm"))
            if stage == "pregrasp":
                for previous in self.moves.values():
                    previous.pop("frames", None)
                self.event("gaph_candidate_selected", instance_id=identity, candidate_id=candidate_id,
                           version=record["version"], arm=arm, geometry_source=candidate.get("geometry_source"),
                           evidence_refs=candidate.get("evidence_refs"))
                result = self.move_leg(arm, candidate["pregrasp_xyz"], candidate["angles_deg"], candidate["path"],
                                       clearance, self.robo.OPEN)
            elif stage == "approach":
                hand = self.robo.state().arm(arm)
                if clearance.opening_at(hand.gripper) + 1e-7 < candidate["required_opening_m"]:
                    return dict(status="NO_FEASIBLE_GRASP", reason="opening_insufficient")
                frames = []
                with capture_lift_frames(self.primitives, arm, frames):
                    result = self.move_leg(arm, candidate["contact_xyz"], candidate["angles_deg"], "line",
                                           clearance, self.robo.OPEN, closing=True)
            else:
                hand = self.robo.state().arm(arm)
                pose = tcp_pose(candidate["contact_xyz"], candidate["angles_deg"])
                actual = clearance.chains[arm].grasp_pose(hand.joints)
                if (np.linalg.norm(pose[:3, 3]-actual[:3, 3]) > tools.ARRIVE_M
                        or kin.rotation_error(pose[:3, :3], actual[:3, :3]) > tools.ARRIVE_DEG):
                    return dict(status="STATE_STALE", reason="unexpected_preclose_pose")
                fit = clearance.contact_clearance(actual, opening=hand.gripper)
                if not fit.get("reason"):
                    fit.update(clearance.close_clearance(actual))
                if fit.get("reason"):
                    self.invalidate("contact_fit_changed")
                    return dict(status="NO_FEASIBLE_GRASP", **fit)
                self.invalidate("gripper_close", identity=identity, attachment="UNKNOWN", attachment_arm=arm)
                self.state.adaptive_invalidate(reason="possible_nearby_contact")
                self.controlled = True
                frames = progress.get("frames", [])
                try:
                    with capture_lift_frames(self.primitives, arm, frames):
                        closed = self.robo.set_gripper(arm, self.robo.CLOSE)
                finally:
                    self.controlled = False
                if closed.holding and not closed.truncated:
                    self.pending_lift[arm] = dict(candidate_id=candidate_id, candidate=candidate, identity=identity,
                        target=record["reference"], start=self.robo.state().arm(arm),
                        holding=bool(closed.holding), lift=False, step=self.step(), verified=False,
                        frames=frames, closure_frame=len(frames) - 1)
                result = dict(status="OK" if closed.holding and not closed.truncated else "GRASP_FAILED",
                              gripper=asdict(closed), reason="motion_budget" if closed.truncated else
                              None if closed.holding else "missed_contact")
                self.contact_failures.pop(identity, None)
                if result["reason"] == "missed_contact":
                    self.offer_contact_recovery(candidate, result, "close")
            self.moves[candidate_id] = dict(stage=stage if result["status"] == "OK" else "failed", step=self.step())
            if stage == "approach" and result["status"] == "OK":
                self.moves[candidate_id]["frames"] = frames
        self.event("gaph_grasp_stage", instance_id=identity, candidate_id=candidate_id, stage=stage, arm=arm, **result)
        return result

    def offer_contact_recovery(self, candidate, result, stage):
        if candidate.get("geometry_grade") != "COARSE_HYPOTHESIS":
            return
        identity, arm, candidate_id = candidate["instance_id"], candidate["arm"], candidate["candidate_id"]
        self.contact_failures[identity] = dict(candidate_id=candidate_id, arm=arm, failed_step=self.step(),
                                              contact_xyz=candidate["contact_xyz"], angles_deg=candidate["angles_deg"],
                                              failure_stage=stage, observed_failure=result["reason"])
        recovery = dict(recover_from=candidate_id, instance_id=identity, arm=arm,
                        missing_fields=["contact_center"], reason="coarse_contact_unverified")
        result["recovery"] = recovery
        self.feedback.append(dict(status=result["status"], stage=stage, reason=result["reason"], recovery=recovery))

    def recovery_feedback(self, result):
        # These statuses have already populated the normal continuation queue.
        if result["status"] in ("NEED_VIEW", "NEED_GEOMETRY_PROGRAM", "PROGRAM_REJECTED") or result.get("layer") == "L2":
            return
        self.feedback.append(dict(source="grasp_recovery", status=result["status"],
            instance_id=result["instance_id"], reason=result.get("reason"), missing_fields=result.get("missing_fields"),
            candidates=result.get("candidates", []),
            pending_precheck_candidates=result.get("pending_precheck_candidates", [])))

    def resume_released_recoveries(self):
        pending = list(self.released_recoveries.items())
        self.released_recoveries.clear()
        for identity, candidate_id in pending:
            if self.remaining() <= 0 or self.robo.state().truncated:
                break
            recovery = self.contact_failures.get(identity)
            if recovery is None or recovery["candidate_id"] != candidate_id:
                continue
            result = self.proposals(identity, recover_from=candidate_id)
            self.event("gaph_recovery_resumed", instance_id=identity, failed_candidate_id=candidate_id,
                       request_id=result["request_id"], status=result["status"], reason=result.get("reason"))
            self.recovery_feedback(result)

    def verify(self, arm):
        pending = self.pending_lift.get(arm)
        if not pending or not pending["lift"] or pending["step"] != self.step():
            return dict(status="UNKNOWN", reason="incomplete_short_lift")
        if pending.get("verification") is not None:
            return pending["verification"]
        result = verify_bound_short_lift(self.primitives, pending["target"], arm, pending["start"],
                                         self.robo.state().arm(arm), pending["holding"])
        frames = pending["frames"]
        if (result["status"] == "unknown" and result.get("close_holding") and result.get("postlift_holding")
                and 0 <= pending["closure_frame"] < len(frames) - 1 and len(frames) < 32
                and all(view["status"] == "unknown" and not view.get("competing_instances")
                        for view in result["identity_views"].values())):
            tracks, pivot_tracks = {}, {}
            other = "left" if arm == "right" else "right"
            for camera in ("cam_head", f"cam_{arm}_wrist", f"cam_{other}_wrist"):
                try:
                    tracks[camera] = selected_motion(self.primitives, pending["target"], arm, frames, camera=camera,
                                                     motion_start=pending["closure_frame"], short_lift=True,
                                                     pivot_tracks=pivot_tracks.setdefault(camera, {}))
                except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                    tracks[camera] = {"status": "unknown", "reason": type(exc).__name__}
            votes = {track["status"] for track in tracks.values()}
            result["bound_track_views"] = tracks
            if "confirmed" in votes and "stationary" not in votes:
                result.update(status="confirmed", identity_source="bound_visible_features")
            elif "stationary" not in votes:
                pivot = pivot_lift_evidence(pivot_tracks)
                result["bound_pivot"] = pivot
                if pivot["status"] == "confirmed":
                    result.update(status="confirmed", identity_source="bound_multiview_pivot")
        if result["status"] == "confirmed":
            self.state.adaptive_invalidate(reason="visual_short_lift", identity=pending["identity"],
                                           attachment="HELD_VERIFIED", attachment_arm=arm)
            pending["verified"] = True
            pending["verification"] = result
            pending["frames"] = []
        elif result.get("close_holding") is True and result.get("postlift_holding") is False:
            # Opening alone cannot tell which object was held or why the contact was lost.
            result["reason"] = "lost_holding_after_short_lift"
            self.offer_contact_recovery(pending["candidate"], result, "lift_verification")
            pending["verification"] = result
            pending["frames"] = []
        self.event("gaph_lift_verification", instance_id=pending["identity"],
                   candidate_id=pending["candidate_id"], arm=arm, **result)
        return result

    def invalidate(self, reason, *, identity=None, attachment=None, attachment_arm=None):
        self.scene_revision += 1
        self.state.adaptive_invalidate(reason=reason, identity=identity, attachment=attachment,
                                       attachment_arm=attachment_arm)
        self.event("gaph_invalidate", instance_id=identity, reason=reason, attachment=attachment,
                   attachment_arm=attachment_arm)

    def motion_event(self, tool, arguments, build):
        before = self.step()
        arm, command = arguments.get("arm"), arguments.get("gripper")
        pending = self.pending_lift.get(arm)
        if not self.controlled and ((pending and not pending["verified"] and command != self.robo.OPEN)
                or tool == "home" and arm == "both" and any(not p["verified"] for p in self.pending_lift.values())):
            raise ValueError("Verify this short lift or explicitly release the gripper before transport")
        try:
            return self.motion(tool, arguments, build)
        finally:
            if not self.controlled and self.step() != before:
                self.invalidate("unclassified_motion")
                if pending and command == self.robo.OPEN:
                    self.state.adaptive_invalidate(reason="released", identity=pending["identity"], attachment="FREE")
                    self.pending_lift.pop(arm, None)
                elif pending and pending["verified"] and not self.provider.host.driver.holding(arm):
                    self.state.adaptive_invalidate(reason="lost_holding_signal", identity=pending["identity"],
                                                   attachment="UNKNOWN", attachment_arm=arm)
                    self.pending_lift.pop(arm, None)
                elif command == self.robo.OPEN:
                    for identity, entry in self.state.records.items():
                        state = entry.get("adaptive")
                        if state and state["attachment"] == "UNKNOWN" and state.get("attachment_arm") == arm:
                            self.state.adaptive_invalidate(reason="open_after_contact", identity=identity,
                                                           attachment="FREE")
                if tool == "grip" and command == self.robo.OPEN and arguments.get("opening", 1.) >= .99:
                    for identity, recovery in self.contact_failures.items():
                        record = self.record(identity)
                        if recovery["arm"] == arm and record and record["attachment"] == "FREE":
                            self.released_recoveries[identity] = recovery["candidate_id"]


PROMPT = """GAPH: select the intended instance with OpenVL/locate_candidate or robo.locate.
Pass the returned object's instance_id positionally, for example robo.task_geometry(located.instance_id,
required_fields=["position"]). Other fields include extents, support_plane, relative_position, region_3d,
surface_normal and axis. For relative_position, pass reference_instance_ids from separately located
instances. Its world offset is the target center minus each reference center and does not specify
a slot opening or clearance. Choose geometry fields for the operation; for an ordinary pick first use
robo.propose_grasps(located.instance_id) on the current evidence.
Choose a READY ID from candidates. If only pending_precheck_candidates are available, call
robo.validate_grasp_candidate(id) and require READY before motion. For a geometry refinement, inspect any
program-derived alternative in pending_precheck_candidates even if the baseline already has READY candidates.
Candidate diagnostics are not executable.
In one Python cell, call grasp_motion(id, 'pregrasp'), then 'approach', 'close', and 'lift',
checking each result and stopping the sequence on the first non-OK result. If lift is OK,
call verify_grasp(arm) in that cell and require confirmed before transport.
For NEED_VIEW, in one Python cell explicitly call move_grasp_view with that view_request_id.
If it returns OK, immediately call refresh_object(instance_id, view_request_id=...) in the same cell.
Use its query_result for a continued recovery, or query again if none is included.
If close or short-lift verification returns recovery, open that gripper, then call
robo.propose_grasps(instance_id) on the same instance in the same cell. The latest failed candidate
is carried by the runtime. The original failed ID can also be passed explicitly. If the cell only
opens the gripper, the resulting GAPH tool feedback includes the recovery query. For a recovery view,
move it and refresh in the same cell when possible. Read the returned query_result for new candidates
or an online request. If short-lift verification returns unknown with holding still present, do not
treat it as a contact failure.
An IK or path failure alone does not request more geometry.
Print compact query results so the same PyRUA session can continue from the current robot state.
"""


def install(kit, harness, provider, options):
    adaptive = AdaptivePerception(kit, provider, options, provider.log)
    kit.gaph = adaptive
    provider.enable_adaptive(adaptive)
    for name, fn in dict(task_geometry=adaptive.task_geometry, propose_grasps=adaptive.proposals,
                         refresh_object=adaptive.refresh, move_grasp_view=adaptive.move_grasp_view,
                         validate_grasp_candidate=adaptive.validate_candidate,
                         grasp_motion=adaptive.grasp_motion, verify_grasp=adaptive.verify).items():
        kit._globals[name] = fn
        setattr(kit.robo, name, fn)
    original = harness.prompt
    extra = ("\nOn NEED_GEOMETRY_PROGRAM, synthesize a new read-only graph for this request and submit "
             "robo.run_geometry_program(result['request_id'], program). Read the node status, revise within the "
             "returned limit, and continue the original task. For recovery, use the recorded failed contact and "
             "look for a different supported contact or closing direction. For a pregrasp refinement, "
             "submit the geometry program before selecting a fallback. " + PROGRAM_HELP) if options.online else ""
    if options.online:
        kit._globals["run_geometry_program"] = adaptive.run_geometry_program
        kit.robo.run_geometry_program = adaptive.run_geometry_program
    harness.prompt = lambda: original() + "\n" + PROMPT + extra
    after_tool = harness.after_tool

    def send_feedback(name, result, records):
        if name == "python":
            adaptive.resume_released_recoveries()
            if adaptive.feedback:
                result.result["gaph_feedback"] = list(adaptive.feedback)
                adaptive.feedback.clear()
        return after_tool(name, result, records)

    harness.after_tool = send_feedback
    harness.provenance["gaph"] = {**asdict(options), "registry_sha256": adaptive.registry_hash}
    adaptive.event("gaph_initialized", options=harness.provenance["gaph"])
    return adaptive
