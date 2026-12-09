"""Episode-scoped orchestration of HexaShell, native grasp checks and AGP."""

from collections import Counter, OrderedDict, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
from time import monotonic, perf_counter
from uuid import uuid4

import numpy as np

from .geometry_program import (FIELDS, PROGRAM_HELP, ProgramRejected, associated_pairs, fit_direction,
                               load_registry, parse_program, program_hash, run_program, verify_correspondences)
from .grasp_proposals import diverse, native_leg, sample_proposals, tcp_pose
from .hexashell_grasp import SHORT_LIFT_M
from .hosts import robodojo_kinematics as kin, robodojo_tools as tools
from .object_state import ObjectState
from .sam3_grasp import associate, bind, expected_region, iou, verify_bound_short_lift

PRIMARY_FIELDS = frozenset({"position", "extents", "support_plane"})
DERIVED_FIELDS = FIELDS | {"relative_position", "local_surface"}
GEOMETRY_GAPS = frozenset({"local_surface", "jaw_contact_clearance", "surface_points",
                           "surface_normal", "axis", "region_3d"})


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
        pick = self.pick(request.instance_id)
        if pick["repair_call"] or not self.online_available():
            return None
        cap = min(self.online_seconds-self.online_elapsed, self.remaining()-self.options.reserve_seconds)
        if cap < 3.:
            return None
        pick["repair_call"] += 1
        self.counters["repair_call"] += 1
        return cap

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

    def record_primary(self, requested, thing, measurement, binding):
        identity = measurement.get("instance_id")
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
            self.feedback.append({key: value for key, value in result.items() if key not in ("fields", "candidates")})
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
        elif payload.get("status") == "BUDGET_EXHAUSTED":
            status = "BUDGET_EXHAUSTED"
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
            if record["source_step"] == self.step():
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
            if len(anchors) >= 4:
                points = np.asarray([row["xyz_m"] for row in anchors])
                if np.linalg.svd(points-points.mean(axis=0), compute_uv=False)[1] >= .003:
                    evidence.update(status="ok", reason=None, xyz_m=np.median(points, axis=0).tolist())
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            evidence.update(status="backend_error", reason=type(exc).__name__)
        if self.record(request.instance_id) is record and record["version"] == version:
            self.state.adaptive_local(request.instance_id, evidence)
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
        if request.reference_instance_ids and center is not None:
            offsets = {}
            for other in request.reference_instance_ids:
                related = self.record(other)
                if (not related or related["status"] != "VALID" or related["attachment"] != "FREE"
                        or self.step()-related["source_step"] > self.options.max_age_steps
                        or related["measurement"].get("center_xyz") is None):
                    break
                offsets[other] = np.subtract(center, related["measurement"]["center_xyz"]).tolist()
                dependencies[other] = related["version"]
            else:
                data["relative_position"] = dict(value=offsets, frame="world", unit="m")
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
            return self.result(request, "OK", record, fields=selected, dependency_versions=deps, layer="L0")
        if missing == {"relative_position"}:
            return self.result(request, "STATE_STALE", record, missing_fields=sorted(missing),
                               dependency_versions=deps, reason="reference_needs_current_observation")
        return self.escalate(request, record, missing, fields=selected, dependency_versions=deps)

    def proposals(self, target, *, top_k=5, constraints=None, operation_id=None, expected_state_version=None):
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
        record, issue = self.current(request)
        if issue:
            return self.result(request, issue, record, candidates=[])
        if self.pick(request.instance_id)["attempt"] >= self.options.max_attempts:
            return self.result(request, "BUDGET_EXHAUSTED", record, candidates=[], reason="grasp_attempts")
        if self.robo.state().truncated:
            return self.result(request, "BUDGET_EXHAUSTED", record, candidates=[], reason="motion_budget")
        selection = self.sample(request, record)
        if selection["status"] == "INSUFFICIENT_GEOMETRY" and set(selection["missing"]) & GEOMETRY_GAPS:
            self.local_geometry(request, record)
            selection = self.sample(request, record)
        options = diverse(selection["feasible"], top_k, self.moves)
        for item in options:
            item.update(scene_revision=self.scene_revision, robot_revision=self.step(), candidate_status="READY",
                        geometry_source="hexashell+roma" if item.get("local_geometry") else "hexashell",
                        evidence_refs=[f"{frame['frame_id']}:{frame['mask_id']}" for frame in record["frames"].values()])
            self.candidates[item["candidate_id"]] = item
        while len(self.candidates) > 48:
            self.candidates.popitem(last=False)
        self.event("gaph_candidate_details", request_id=request.request_id, operation_id=request.operation_id,
                   instance_id=request.instance_id, candidates=options, raw_samples=selection["raw_samples"],
                   expensive_checks=selection["expensive_checks"], planning_seconds=selection.get("planning_seconds"))
        public = [dict(candidate_id=c["candidate_id"], arm=c["arm"], angles_deg=c["angles_deg"],
                       pregrasp_xyz=c["pregrasp_xyz"], contact_xyz=c["contact_xyz"], executable=True,
                       candidate_status="READY", rank_score=c["rank_score"]) for c in options]
        summary = dict(candidates=public, rejection_summary=selection["rejection_summary"])
        if options:
            return self.result(request, "OK", record, **summary, layer="L0")
        if selection["status"] != "INSUFFICIENT_GEOMETRY":
            status = selection["status"] if selection["status"] != "OK" else "NO_FEASIBLE_GRASP"
            return self.result(request, status, record, **summary)
        return self.escalate(request, record, set(selection["missing"]), **summary)

    def sample(self, request, record):
        key = (request.instance_id, record["version"], self.scene_revision, self.step(),
               program_hash(request.constraints))
        if key not in self.proposal_cache:
            try:
                self.proposal_cache[key] = sample_proposals(
                    self.robo, self.provider, request.instance_id, record, self.options, request.constraints)
            except (RuntimeError, OSError) as exc:
                return dict(status="CHECK_UNAVAILABLE", feasible=[], missing=["native_motion_check"],
                            raw_samples=0, expensive_checks=0, rejection_summary={type(exc).__name__: 1})
            if len(self.proposal_cache) > 16:
                self.proposal_cache.popitem(last=False)
        else:
            self.event("gaph_candidate_cache_hit", instance_id=request.instance_id, request_id=request.request_id)
        return self.proposal_cache[key]

    def escalate(self, request, record, missing, **data):
        pairs = associated_pairs(record["frames"], record["measurement"].get("center_xyz"))
        # A region program can use the associated silhouettes already present
        # in the snapshot. Wrist motion is reserved for missing observations.
        view = None if missing == {"region_3d"} and pairs else self.suggest_view(request, record, missing)
        if view is not None:
            return self.result(request, "NEED_VIEW", record, missing_fields=sorted(missing), view_suggestion=view, **data)
        needed = sorted(missing & FIELDS)
        if missing & {"local_surface", "jaw_contact_clearance"}:
            needed = sorted(set(needed) | {"surface_points", "region_3d"})
        if not needed or not pairs or (record.get("local") or {}).get("status") == "backend_error":
            return self.result(request, "INSUFFICIENT_GEOMETRY", record, missing_fields=sorted(missing), **data)
        pick = self.pick(request.instance_id)
        if self.registry and not pick["recipe"]:
            for recipe in self.registry:
                expected = list(recipe["program"]["outputs"])
                if set(expected) <= set(needed) and len(record["frames"]) >= recipe.get("min_views", 2):
                    pick["recipe"] += 1
                    report = self.execute_program(request, record, recipe["program"], needed, "L1", recipe["id"])
                    if report["fields"]:
                        return self.retry(request, record)
                    break
        if not self.options.online:
            return self.result(request, "INSUFFICIENT_GEOMETRY", record, missing_fields=sorted(missing), **data)
        prior = next((p for p in reversed(tuple(self.requests.values()))
                      if p["request"].instance_id == request.instance_id and p["version"] == record["version"]
                      and p["needed"] == needed and p["request"].region_hint == request.region_hint), None)
        if prior and not prior.get("closed"):
            return {**prior["result"], **data}
        if (not self.online_available() or pick["online_trigger"]
                or self.counters["online_trigger"] >= self.options.max_online_episode):
            return self.result(request, "BUDGET_EXHAUSTED", record, missing_fields=sorted(missing),
                               reason="online_search_limit", **data)
        pick["online_trigger"] += 1
        self.counters["online_trigger"] += 1
        result = self.result(request, "NEED_GEOMETRY_PROGRAM", record, missing_fields=sorted(missing),
            program_fields=needed, cameras=list(record["frames"]), layer="L2",
            observation_refs=[f"{f['frame_id']}:{f['mask_id']}" for f in record["frames"].values()],
            frame_step=record["source_step"], active_view_attempts=pick["view"],
            validated_anchor_count=len((record.get("local") or {}).get("anchors", [])),
            submissions_remaining=self.options.max_submissions, **data)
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
            result = self.proposals(request.instance_id, top_k=self.options.max_top_k,
                constraints=request.constraints, operation_id=request.operation_id,
                expected_state_version=record["version"])
        return result

    def execute_program(self, request, record, program, needed, layer, recipe_id=None):
        version, scene = record["version"], self.scene_revision
        snapshot = dict(scope=[self.episode, request.instance_id, version, request.request_id],
                        frames=record["frames"], measurement=record["measurement"],
                        anchors=(record.get("local") or {}).get("anchors", ()), region_hint=request.region_hint)
        deadline = monotonic() + min(self.options.max_program_seconds, max(0., self.remaining()))
        if layer == "L2":
            deadline = min(deadline, monotonic() + self.online_seconds - self.online_elapsed)
        report = run_program(program, snapshot, needed, deadline=deadline, max_steps=self.options.max_program_steps)
        if layer == "L2":
            self.online_elapsed += report["seconds"]
        if self.record(request.instance_id) is not record or record["version"] != version or scene != self.scene_revision:
            report.update(status="REJECTED", reason="stale_program_dependencies", fields={})
        if report["fields"]:
            scope = record.setdefault("derived", {}).setdefault(request.region_hint, {})
            novel = {name: value for name, value in report["fields"].items()
                     if name not in scope}
            # Keep stronger existing fields. Only independently validated new fields enter ObjectState.
            if novel:
                scope.update(novel)
                record["version"] += 1
                if ("surface_points" in novel and request.region_hint is None
                        and (record.get("local") or {}).get("status") != "ok"):
                    points = np.asarray(novel["surface_points"]["value"])
                    if np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[1] >= .003:
                        record["local"].update(status="ok", xyz_m=np.median(points, axis=0).tolist())
            else:
                report.update(status="PARTIAL", reason="no_new_evidence")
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
            return self.result(request, "PROGRAM_REJECTED", record, reason=str(exc),
                               submissions_remaining=self.options.max_submissions-pick["submissions"])
        if digest in pending["hashes"]:
            return self.result(request, "PROGRAM_REJECTED", record, reason="duplicate_program")
        pending["hashes"].add(digest)
        execution = self.execute_program(request, record, program, pending["needed"], "L2")
        public = {key: execution[key] for key in ("reason", "missing_fields", "program_hash")}
        public["node_status"] = [(n["node"], n["status"], n["support_count"]) for n in execution["trace"]]
        public["fields"] = {name: {key: value[key] for key in ("evidence_id", "grade", "point_count")}
                            for name, value in execution["fields"].items()}
        if execution["fields"]:
            pending.update(closed=True, version=record["version"])
            public["query_result"] = self.retry(request, record)
        elif pick["submissions"] < self.options.max_submissions:
            self.next_repair = request
        else:
            pending["closed"] = True
        status = execution["status"] if execution["status"] in ("OK", "PARTIAL") else "PROGRAM_REJECTED"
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
        public = dict(view_request_id=ticket_id, target_instance=request.instance_id,
                      target_state_version=record["version"], missing_fields=sorted(missing),
                      desired_view_property="unoccluded wrist view with useful parallax",
                      prior_quality=quality, tcp_distance_m=distance,
                      progress_criterion="increased associated views, local support or reduced uncertainty",
                      remaining_views=self.options.max_view_pick-pick["view"]-1,
                      pose={**pose, "path": path})
        pick["view"] += 1
        self.counters["view"] += 1
        self.view_requests[ticket_id] = dict(identity=request.instance_id, version=record["version"], step=self.step(),
            revision=self.scene_revision, pose=pose, public=public, quality=quality, stage="issued")
        self.event("gaph_view_requested", request_id=request.request_id, operation_id=request.operation_id,
                   seconds=perf_counter()-started, **public)
        return public

    @staticmethod
    def view_quality(record):
        return dict(associated_views=len(record["frames"]),
                    error_estimate_mm=record["measurement"].get("error_estimate_mm"),
                    anchors=len((record.get("local") or {}).get("anchors", [])))

    def move_grasp_view(self, view_request_id):
        ticket = self.view_requests.get(view_request_id)
        if (ticket is None or ticket["stage"] != "issued" or ticket["step"] != self.step()
                or ticket["revision"] != self.scene_revision
                or self.record(ticket["identity"])["version"] != ticket["version"]):
            return dict(status="STATE_STALE", reason="obsolete_view_request")
        pose = ticket["pose"]
        record = self.record(ticket["identity"])
        clearance = self.provider.grasp_clearance(ticket["identity"], record["measurement"].get("error_estimate_mm"))
        ticket["stage"] = "attempted"
        outcome = self.move_leg(pose["arm"], pose["xyz"], [pose[k] for k in ("pitch", "yaw", "roll")],
                                ticket["public"]["pose"]["path"], clearance, self.robo.OPEN)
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
        result = self.refresh(request.instance_id, reason="view_request_fulfillment")
        updated = self.record(request.instance_id)
        observed = result["status"] == "OK" and updated["source_step"] == self.step()
        before, after = ticket["quality"], self.view_quality(updated)
        previous_error, current_error = before["error_estimate_mm"], after["error_estimate_mm"]
        gain = observed and (after["associated_views"] > before["associated_views"] or
            (previous_error is not None and current_error is not None and current_error + .5 < previous_error))
        self.event("gaph_view_outcome", instance_id=request.instance_id, view_request_id=ticket_id,
                   fulfilled=observed, information_gain=gain, before=before, after=after)
        return {**result, "view_request_id": ticket_id, "fulfilled": observed, "information_gain": gain}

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
            result = self.move_leg(arm, xyz, candidate["angles_deg"], "line", clearance, self.robo.KEEP)
            pending.update(lift=result["status"] == "OK", step=self.step())
        else:
            if (record["version"] != candidate["state_version"] or record["status"] not in ("VALID", "PARTIAL")
                    or candidate["scene_revision"] != self.scene_revision
                    or self.step()-record["source_step"] > self.options.max_age_steps):
                return dict(status="STATE_STALE", reason="candidate_dependencies_changed")
            expected = {"pregrasp": None, "approach": "pregrasp", "close": "approach"}[stage]
            if (progress and progress["step"] != self.step()
                    or (progress["stage"] if progress else None) != expected):
                return dict(status="STATE_STALE", reason="grasp_stage_order_or_robot_changed")
            if arm in self.pending_lift:
                return dict(status="STATE_STALE", reason="pending_lift_verification")
            clearance = self.provider.grasp_clearance(identity, record["measurement"].get("error_estimate_mm"))
            if stage == "pregrasp":
                pick = self.pick(identity)
                if pick["attempt"] >= self.options.max_attempts:
                    return dict(status="BUDGET_EXHAUSTED", reason="grasp_attempts")
                pick["attempt"] += 1
                self.event("gaph_candidate_selected", instance_id=identity, candidate_id=candidate_id,
                           version=record["version"], arm=arm)
                result = self.move_leg(arm, candidate["pregrasp_xyz"], candidate["angles_deg"], candidate["path"],
                                       clearance, self.robo.OPEN)
            elif stage == "approach":
                hand = self.robo.state().arm(arm)
                if clearance.opening_at(hand.gripper) + 1e-7 < candidate["required_opening_m"]:
                    return dict(status="NO_FEASIBLE_GRASP", reason="opening_insufficient")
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
                self.invalidate("gripper_close", identity=identity, attachment="UNKNOWN")
                self.state.adaptive_invalidate(reason="possible_nearby_contact")
                self.controlled = True
                try:
                    closed = self.robo.set_gripper(arm, self.robo.CLOSE)
                finally:
                    self.controlled = False
                if closed.holding and not closed.truncated:
                    self.pending_lift[arm] = dict(candidate_id=candidate_id, identity=identity,
                        target=record["reference"], start=self.robo.state().arm(arm),
                        holding=bool(closed.holding), lift=False, step=self.step(), verified=False)
                result = dict(status="OK" if closed.holding and not closed.truncated else "GRASP_FAILED",
                              gripper=asdict(closed), reason=None if closed.holding else "missed_contact")
            self.moves[candidate_id] = dict(stage=stage if result["status"] == "OK" else "failed", step=self.step())
        self.event("gaph_grasp_stage", instance_id=identity, candidate_id=candidate_id, stage=stage, arm=arm, **result)
        return result

    def verify(self, arm):
        pending = self.pending_lift.get(arm)
        if not pending or not pending["lift"]:
            return dict(status="UNKNOWN", reason="incomplete_short_lift")
        result = verify_bound_short_lift(self.primitives, pending["target"], arm, pending["start"],
                                         self.robo.state().arm(arm), pending["holding"])
        if result["status"] == "confirmed":
            self.state.adaptive_invalidate(reason="visual_short_lift", identity=pending["identity"],
                                           attachment="HELD_VERIFIED")
            pending["verified"] = True
        self.event("gaph_lift_verification", instance_id=pending["identity"], **result)
        return result

    def invalidate(self, reason, *, identity=None, attachment=None):
        self.scene_revision += 1
        self.state.adaptive_invalidate(reason=reason, identity=identity, attachment=attachment)
        self.event("gaph_invalidate", instance_id=identity, reason=reason, attachment=attachment)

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
                                                   attachment="UNKNOWN")
                    self.pending_lift.pop(arm, None)
                elif command == self.robo.OPEN:
                    for identity, entry in self.state.records.items():
                        state = entry.get("adaptive")
                        if state and state["attachment"] == "UNKNOWN":
                            self.state.adaptive_invalidate(reason="open_after_contact", identity=identity,
                                                           attachment="FREE")


PROMPT = """GAPH: select the intended instance with OpenVL/locate_candidate or robo.locate.
Use task_geometry(instance_id, required_fields=[...]) for geometry such as position, extents, support_plane,
relative_position, region_3d, surface_normal or axis. For a pick use propose_grasps(instance_id).
Choose a READY candidate ID. Call grasp_motion(id, 'pregrasp'), then 'approach', then 'close', then 'lift'
only after each preceding stage returns OK. Call verify_grasp(arm) and inspect its visual result before transport.
For NEED_VIEW call move_grasp_view(result['view_suggestion']['view_request_id']) explicitly, then
refresh_object(instance_id, view_request_id=...) and query again. Stop/replan on motion/geometry failure.
Print compact query results so the same PyRUA session can continue from the current robot state.
"""


def install(kit, harness, provider, options):
    adaptive = AdaptivePerception(kit, provider, options, provider.log)
    kit.gaph = adaptive
    provider.enable_adaptive(adaptive)
    for name, fn in dict(task_geometry=adaptive.task_geometry, propose_grasps=adaptive.proposals,
                         refresh_object=adaptive.refresh, move_grasp_view=adaptive.move_grasp_view,
                         grasp_motion=adaptive.grasp_motion, verify_grasp=adaptive.verify).items():
        kit._globals[name] = fn
        setattr(kit.robo, name, fn)
    original = harness.prompt
    extra = ("\nOn NEED_GEOMETRY_PROGRAM, synthesize a new read-only graph for this request and submit "
             "run_geometry_program(result['request_id'], program). Read the node status, revise within the "
             "returned limit, and continue the original task. " + PROGRAM_HELP) if options.online else ""
    if options.online:
        kit._globals["run_geometry_program"] = adaptive.run_geometry_program
    harness.prompt = lambda: original() + "\n" + PROMPT + extra
    after_tool = harness.after_tool

    def send_feedback(name, result, records):
        if name == "python" and adaptive.feedback:
            result.result["gaph_feedback"] = list(adaptive.feedback)
            adaptive.feedback.clear()
        return after_tool(name, result, records)

    harness.after_tool = send_feedback
    harness.provenance["gaph"] = {**asdict(options), "registry_sha256": adaptive.registry_hash}
    adaptive.event("gaph_initialized", options=harness.provenance["gaph"])
    return adaptive
