"""Read-only AGP graph runtime shared by discovery, frozen recipes and PyRUA."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import monotonic

import numpy as np

from .phase_geometry import triangulate_point
from .visible_correspondence import contains

SCHEMA_VERSION = 1
MAX_STEPS = 16
FIELDS = frozenset({"surface_normal", "axis", "region_3d", "surface_points", "contact_center"})
PROGRAM_HELP = (
    'Submit JSON with schema=1, steps (nodes with id and op), and '
    'outputs (map requested field names to node IDs). Use inputs to list earlier node IDs. '
    'anchors and outline are zero-input point sources. Inspect validated_anchor_count: '
    'if zero, anchors cannot support a result; associated silhouettes may support a coarse outline. '
    'trim takes one point input and requires a top-level numeric "fraction" between 0 and 0.25. '
    'enough takes one point input and requires a top-level integer "minimum" between 1 and 64. '
    'It returns a boolean. choose requires exactly "inputs":["condition_id","true_value_id","false_value_id"], '
    'with matching value types. There are no separate then/else keys. '
    'plane, axis and bounds each take one point set; bounds gives a region_3d. '
    'slice_axis takes a point set and an axis node from the same source. Give it a top-level '
    '"interval":[low,high] within [0,1] along the observed extent, increasing toward the positive fitted axis. '
    'contact_center takes one point set and proposes a supported local point for native grasp sampling. '
    'Outline support is coarse and does not establish surface contact or bypass the full collision checks. '
    'A node may use when or unless with an earlier boolean ID. Omit unsupported or unrequested outputs. '
    'An optional top-level request_view_unless names a boolean node. It requests a new observation '
    'only if the node is false and the validated geometry is still missing a requested field. '
    'Only requested fields that pass independent validation are returned.'
)


def program_hash(program):
    return sha256(json.dumps(program, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Value:
    kind: str
    data: object
    supports: tuple[int, ...] = ()
    source: str = ""


class ProgramRejected(ValueError):
    pass


def associated_pairs(frames, center):
    if center is None:
        return []
    center = np.asarray(center)
    pairs = []
    for a, b in combinations(frames, 2):
        first, second = frames[a]["view"], frames[b]["view"]
        rays = [center - v.pos for v in (first, second)]
        scale = np.linalg.norm(rays[0]) * np.linalg.norm(rays[1])
        if scale <= 0 or any(v.project(center)[2] <= 0 for v in (first, second)):
            continue
        sin = np.linalg.norm(np.cross(*rays)) / scale
        if sin >= np.sin(np.deg2rad(5.)):
            pairs.append((float(sin), a, b))
    return sorted(pairs, reverse=True)


def verify_correspondences(frames, readings, measurement, table_z):
    """Recompute points from actual full-image match pixels, never from a program's claims."""
    center = measurement.get("center_xyz")
    size = [measurement.get(key) for key in ("length_m", "width_m", "height_m")]
    error = measurement.get("error_estimate_mm")
    if center is None or None in size or error is None or not np.isfinite([*center, *size, error]).all():
        return []
    accepted = []
    xy_limit = np.hypot(*size[:2]) / 2. + error / 1000.
    slack = max(.004, error / 1000.)
    for reading in readings[:64]:
        names = reading.get("cameras", ())
        pixels = [reading.get("source_rc"), reading.get("target_rc")]
        if (len(names) != 2 or len(set(names)) != 2 or not all(name in frames for name in names)
                or any(pixel is None for pixel in pixels)):
            continue
        picked = [frames[name] for name in names]
        if not all(contains(frame["mask"] & ~frame["robot"], [pixel])[0]
                   for frame, pixel in zip(picked, pixels)):
            continue
        fit = triangulate_point([frame["view"] for frame in picked], pixels, pixel_sigma_px=2.,
                                min_ray_angle_deg=5., max_reprojection_px=4., max_std_m=.02)
        if fit["status"] != "ok":
            continue
        point = np.asarray(fit["xyz_m"])
        if (np.linalg.norm(point[:2] - np.asarray(center[:2])) > xy_limit
                or point[2] < table_z - slack or point[2] > measurement["top_z"] + slack):
            continue
        # A third unobstructed associated view can rule out an apparently good match.
        supported = True
        for name, frame in frames.items():
            if name in names:
                continue
            row, col, depth = frame["view"].project(point)
            if (depth > 0 and 0 <= row < frame["mask"].shape[0] and 0 <= col < frame["mask"].shape[1]
                    and not contains(frame["robot"], [[row, col]])[0]
                    and not contains(frame["mask"], [[row, col]])[0]):
                supported = False
                break
        if supported and all(np.linalg.norm(point - old["xyz_m"]) > .001 for old in accepted):
            accepted.append(dict(xyz_m=fit["xyz_m"], cameras=list(names), pixels_rc=pixels,
                                 conditional_std_m=max(fit["std_xyz_m"]),
                                 reprojection_px=max(fit["diagnostics"]["reprojection_error_px"])))
    return accepted


def outline_points(snapshot):
    measurement, frames = snapshot["measurement"], snapshot["frames"]
    center = measurement.get("center_xyz")
    sizes = [measurement.get(key) for key in ("length_m", "width_m", "height_m")]
    if (len(frames) < 2 or center is None or None in sizes or not np.isfinite([*center, *sizes]).all()
            or any(size <= 0 for size in sizes) or not associated_pairs(frames, center)):
        return np.empty((0, 3))
    # Deterministic coarse occupancy probes. A visual hull can include empty
    # space and never certifies a surface, contact normal or obstacle-free volume.
    radius = max(sizes[:2]) / 2.
    axes = [np.linspace(x - radius, x + radius, 11) for x in center[:2]]
    axes.append(np.linspace(measurement["top_z"] - sizes[2], measurement["top_z"], 7))
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    kept = np.ones(len(points), dtype=bool)
    for frame in frames.values():
        row, col, depth = frame["view"].project(points)
        kept &= (depth > 0) & contains(frame["mask"] & ~frame["robot"], np.c_[row, col])
    if snapshot.get("region_hint") is not None:
        low, high = snapshot["region_hint"]
        kept &= ((points >= low) & (points <= high)).all(axis=1)
    return points[kept]


def fit_direction(points, kind):
    if len(points) < 4:
        return None
    center = np.mean(points, axis=0)
    _, singular, axes = np.linalg.svd(points - center, full_matrices=False)
    if kind == "plane":
        normal = axes[-1]
        if singular[1] < .006 or np.max(np.abs((points - center) @ normal)) > .003:
            return None
        return normal if normal[2] >= 0 else -normal
    if singular[0] < .012 or singular[0] < 2. * singular[1]:
        return None
    direction = axes[0]
    return direction if direction[np.argmax(np.abs(direction))] >= 0 else -direction


def local_surface_center(points):
    points = np.asarray(points, dtype=float)
    if (len(points) >= 4 and np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[1] >= .003):
        return np.median(points, axis=0)
    return None


def contact_center(points):
    if len(points) < 6:
        return None
    center = local_surface_center(points)
    if center is None or np.linalg.svd(points[:, :2] - points[:, :2].mean(axis=0),
                                       compute_uv=False)[1] < .003:
        return None
    # Keep the seed on a supported point, including its measured/visual-hull height.
    return points[np.argmin(np.sum((points - center) ** 2, axis=1))]


def parse_program(program, requested, max_steps):
    required = {"schema", "steps", "outputs"}
    if (not isinstance(program, dict) or not required <= program.keys()
            or program.keys() - required - {"request_view_unless"}
            or type(program["schema"]) is not int or program["schema"] != SCHEMA_VERSION):
        raise ProgramRejected("invalid_program_schema")
    steps, outputs = program["steps"], program["outputs"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= max_steps or not isinstance(outputs, dict):
        raise ProgramRejected("invalid_node_budget_or_outputs")
    if not outputs or not set(outputs) <= FIELDS.intersection(requested):
        raise ProgramRejected("undeclared_or_unrequested_output")
    arity = {"anchors": 0, "outline": 0, "trim": 1, "enough": 1, "plane": 1, "axis": 1,
             "bounds": 1, "choose": 3, "slice_axis": 2, "contact_center": 1}
    known = {}
    for step in steps:
        if not isinstance(step, dict):
            raise ProgramRejected("invalid_node")
        op, name = step.get("op"), step.get("id")
        if not isinstance(op, str) or op not in arity:
            raise ProgramRejected("unregistered_operation")
        if not isinstance(name, str) or not name.isidentifier() or len(name) > 32 or name in known:
            raise ProgramRejected("invalid_node_id")
        fields = {"id", "op", "inputs", "when", "unless"}
        fields |= {"fraction"} if op == "trim" else {"minimum"} if op == "enough" else set()
        if op == "slice_axis":
            fields.add("interval")
        if set(step) - fields:
            raise ProgramRejected(f"{name}:{op} allows only {', '.join(sorted(fields))}")
        if "when" in step and "unless" in step:
            raise ProgramRejected(f"{name}:{op} accepts only one of when and unless")
        refs = step.get("inputs", [])
        gates = [step[key] for key in ("when", "unless") if key in step]
        if not isinstance(refs, list) or len(refs) != arity[op]:
            raise ProgramRejected(f"{name}:{op} requires {arity[op]} inputs")
        if not all(isinstance(ref, str) and ref in known for ref in refs + gates):
            raise ProgramRejected(f"{name}:{op} inputs and gates must reference earlier node IDs")
        if any(known[ref] != "bool" for ref in gates):
            raise ProgramRejected(f"{name}:{op} gate must reference a boolean node")
        if op == "trim" and (type(step.get("fraction")) not in (float, int)
                             or not 0 <= step["fraction"] <= .25):
            raise ProgramRejected(f"{name}:trim requires numeric fraction in [0, 0.25]")
        if op == "enough" and (type(step.get("minimum")) is not int or not 1 <= step["minimum"] <= 64):
            raise ProgramRejected(f"{name}:enough requires integer minimum in [1, 64]")
        if op == "slice_axis":
            interval = step.get("interval")
            if (not isinstance(interval, list) or len(interval) != 2
                    or not all(type(v) in (int, float) for v in interval)
                    or not 0 <= interval[0] < interval[1] <= 1):
                raise ProgramRejected(f"{name}:slice_axis requires interval [low, high] within [0, 1]")
            if tuple(known[ref] for ref in refs) != ("points", "axis"):
                raise ProgramRejected(f"{name}:slice_axis requires a point set and an axis")
        if op == "choose":
            condition, first, second = (known[ref] for ref in refs)
            if condition != "bool" or first != second:
                raise ProgramRejected(f"{name}:choose requires a boolean and two values of the same type")
            known[name] = first
        else:
            if refs and known[refs[0]] != "points":
                raise ProgramRejected(f"{name}:{op} requires a point set")
            known[name] = {"anchors": "points", "outline": "points", "trim": "points",
                           "slice_axis": "points", "enough": "bool"}.get(op, op)
    if not all(isinstance(ref, str) and ref in known for ref in outputs.values()):
        raise ProgramRejected("invalid_output_reference")
    view_gate = program.get("request_view_unless")
    if "request_view_unless" in program and (not isinstance(view_gate, str) or known.get(view_gate) != "bool"):
        raise ProgramRejected("request_view_unless requires a boolean node ID")
    return steps, outputs, view_gate


def validate_output(field, result, anchors, outline):
    """Determine trusted field values from observation support and node lineage."""
    if result is None:
        return None
    kind = {"surface_points": "points", "surface_normal": "plane", "axis": "axis",
            "region_3d": "bounds", "contact_center": "contact_center"}[field]
    if result.kind != kind or result.source not in ("anchors", "outline"):
        return None
    source = anchors if result.source == "anchors" else outline
    if (source is None or not result.supports or len(set(result.supports)) != len(result.supports)
            or any(i < 0 or i >= len(source) for i in result.supports)):
        return None
    points = source[list(result.supports)]
    if not np.isfinite(points).all():
        return None
    if kind == "bounds":
        if len(points) < 4 or np.count_nonzero(np.ptp(points, axis=0) > .003) < 2:
            return None
        value = np.stack((points.min(axis=0), points.max(axis=0)))
    elif kind == "contact_center":
        value = contact_center(points)
    elif result.source != "anchors" and kind != "axis":
        return None
    elif kind == "points":
        value = points if len(points) >= 4 else None
    else:
        value = fit_direction(points, kind)
        if kind == "axis" and result.source == "outline":
            full_axis = fit_direction(source, "axis")
            # Silhouette points only support a coarse tabletop heading. A trim
            # must not create a direction absent from the full visual hull.
            if (value is None or full_axis is None or abs(value[2]) > .15 or abs(full_axis[2]) > .15
                    or abs(value @ full_axis) < np.cos(np.deg2rad(15.))):
                return None
        if value is not None:
            # Check withheld material points when the program trimmed the fit.
            remainder = np.delete(source, list(result.supports), axis=0)
            if kind == "plane" and len(remainder) >= 3:
                residual = np.abs((remainder - np.mean(points, axis=0)) @ value)
                if np.median(residual) > .006:
                    return None
    if value is None or not np.allclose(value, result.data, atol=1e-7, rtol=0.):
        return None
    evidence = dict(value=value.tolist(), source=result.source, point_count=len(points),
                    grade="OBSERVED_LOCAL" if result.source == "anchors" else "COARSE_VISUAL_HULL",
                    frame="world", unit="unit_vector" if kind in ("plane", "axis") else "m",
                    independently_measured_error=False, support_indices=list(result.supports))
    if kind == "contact_center":
        column = source[np.linalg.norm(source[:, :2] - value[:2], axis=1) <= .003]
        evidence["max_supported_z_m"] = float(column[:, 2].max())
    return evidence


def run_program(program, snapshot, requested, *, deadline, max_steps=MAX_STEPS):
    started = monotonic()
    trace, values, fields = [], {}, {}
    fingerprint = None
    try:
        steps, outputs, view_gate = parse_program(program, requested, max_steps)
        fingerprint = program_hash(program)
        anchor_points = np.asarray([row["xyz_m"] for row in snapshot.get("anchors", ())]).reshape(-1, 3)
        if snapshot.get("region_hint") is not None:
            low, high = snapshot["region_hint"]
            anchor_points = anchor_points[((anchor_points >= low) & (anchor_points <= high)).all(axis=1)]
        outline = None
        for node in steps:
            if monotonic() >= deadline:
                raise TimeoutError("program_deadline")
            start = monotonic()
            op, name = node["op"], node["id"]
            args = [values[key] for key in node.get("inputs", ())]
            result = None
            when = node.get("when") or node.get("unless")
            branch = values.get(when)
            if when and (branch is None or branch.kind != "bool" or branch.data != ("when" in node)):
                pass
            elif op in ("anchors", "outline"):
                if op == "outline" and outline is None:
                    outline = outline_points(snapshot)
                points = anchor_points if op == "anchors" else outline
                result = Value("points", points, tuple(range(len(points))), op)
            elif op == "enough":
                result = Value("bool", args[0] is not None and args[0].kind == "points"
                               and len(args[0].supports) >= node["minimum"])
            elif op == "choose":
                if args[0] is not None and args[0].kind == "bool":
                    result = args[1 if args[0].data else 2]
            elif args[0] is not None and args[0].kind == "points" and args[0].supports:
                item = args[0]
                points = item.data
                if op == "trim":
                    distances = np.linalg.norm(points - np.median(points, axis=0), axis=1)
                    indices = np.argsort(distances, kind="stable")[:max(1, int(len(points) * (1 - node["fraction"])))]
                    result = Value("points", points[indices], tuple(item.supports[i] for i in indices), item.source)
                elif op == "slice_axis":
                    axis = args[1]
                    if axis is not None and axis.source == item.source:
                        distances = points @ axis.data
                        span = np.ptp(distances)
                        if span > .003:
                            positions = (distances - distances.min()) / span
                            low, high = node["interval"]
                            indices = np.flatnonzero((low <= positions) & (positions <= high))
                            result = Value("points", points[indices],
                                           tuple(item.supports[i] for i in indices), item.source)
                else:
                    if op == "bounds":
                        value = np.stack((points.min(axis=0), points.max(axis=0)))
                    elif op == "contact_center":
                        value = contact_center(points)
                    else:
                        value = fit_direction(points, op)
                    if value is not None:
                        result = Value(op, value, item.supports, item.source)
            values[name] = result
            trace.append(dict(node=name, op=op, inputs=node.get("inputs", []),
                              evidence_id=program_hash([snapshot["scope"], fingerprint, name])[:24]
                              if result is not None else None,
                              status="ok" if result is not None else "unavailable",
                              support_count=len(result.supports) if result is not None else 0,
                              seconds=monotonic()-start))
        for field, ref in outputs.items():
            if monotonic() >= deadline:
                raise TimeoutError("program_deadline")
            result = validate_output(field, values[ref], anchor_points, outline)
            if result:
                result["evidence_id"] = program_hash([snapshot["scope"], fingerprint, field, ref])[:24]
                fields[field] = result
        status = "OK" if set(requested) <= fields.keys() else "PARTIAL" if fields else "REJECTED"
        reason = None if fields else "no_independently_supported_output"
        gate = values.get(view_gate)
        if status != "OK" and gate is not None and gate.data is False:
            status, reason = "NEED_VIEW", "program_observation_gap"
        if monotonic() >= deadline:
            raise TimeoutError("program_deadline")
    except (ProgramRejected, TimeoutError) as exc:
        status, fields, reason = ("TIMEOUT" if isinstance(exc, TimeoutError) else "REJECTED"), {}, str(exc)
    return dict(status=status, reason=reason, program_hash=fingerprint, trace=trace, fields=fields,
                missing_fields=sorted(set(requested)-fields.keys()), seconds=monotonic()-started)


def load_registry(path):
    if path is None:
        return (), None
    raw = Path(path).read_bytes()
    registry = json.loads(raw)
    if registry.get("schema") != SCHEMA_VERSION or not isinstance(registry.get("recipes"), list):
        raise ValueError("Invalid frozen AGP registry schema")
    for recipe in registry["recipes"]:
        parse_program(recipe["program"], recipe["fields"], MAX_STEPS)
        if recipe["program_hash"] != program_hash(recipe["program"]):
            raise ValueError("Frozen AGP recipe hash differs")
    return tuple(registry["recipes"]), sha256(raw).hexdigest()
