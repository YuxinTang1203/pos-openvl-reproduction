"""Finite, instance-bound state and budgets for a local physical interaction."""
from dataclasses import dataclass, field

import numpy as np


class InstanceGeometry:
    """Instance-local shape priors and observation-local world estimates.

    Only an explicit, geometrically associated binding may carry an identity
    across frames. Text queries never establish identity. Native height means
    height above the table, so it is stored as a pose prior, not object size.
    """
    def __init__(self):
        self.records = {}
        self.bindings = {}
        self.selected = None

    def bind(self, frame, camera, mask, *, view=None, robot=None):
        import hashlib
        key = (frame, camera, hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest())
        identity = self.selected or self.bindings.get(key)
        if identity is None and view is not None:
            from .sam3_grasp import associate, expected_region, iou
            if robot is None:
                robot = np.zeros(view.shape, dtype=bool)
            candidates, identities = [], []
            for name, entry in self.records.items():
                prediction = entry.get('prediction')
                if prediction is None or prediction.get('surface') is None:
                    continue
                region = expected_region(view, prediction['surface'], robot)
                if region is not None:
                    candidates.append(region)
                    identities.append(name)
            index, _, overlap = associate(mask & ~robot, candidates)
            rival = max((iou(mask & ~robot, candidate) for j, candidate in enumerate(candidates)
                         if j != index), default=0.)
            # Two instance histories remain distinct even if their projections
            # overlap; the detector's duplicate-mask shortcut cannot merge them.
            if index is not None and overlap >= .40 and overlap-rival >= .10:
                identity = identities[index]
        if identity is None:
            identity = f'instance-{len(self.records) + 1}'
        record = self.records.setdefault(identity, {'shape': None, 'pose': None})
        self.bindings[key] = identity
        return identity

    def prior(self, identity, frame):
        pose = self.records[identity]['pose']
        return pose['native_height'] if pose is not None and pose['frame'] == frame else None

    def observe(self, identity, frame, measurement, geometry, *, surface=None):
        record = self.records[identity]
        if measurement['views'] < 2 or geometry is None:
            return
        record['pose'] = {'frame': frame, 'center_xyz': list(geometry['center_xyz']),
                          'top_z': geometry['top_z'],
                          'native_height': (float(measurement['height_m']), measurement['kind'], measurement['match'])}
        record['prediction'] = {'center_xyz': np.array(geometry['center_xyz']),
                                'surface': None if surface is None else np.array(surface, copy=True),
                                'source_frame': frame, 'kind': 'visual_measurement'}
        if record['shape'] is None:
            # Horizontal footprint dimensions are conditional estimates. Do not
            # mislabel top_z - TABLE_Z as intrinsic object height after a move.
            record['shape'] = {'width_m': geometry['width_m'], 'length_m': geometry['length_m'],
                               'height_m': None, 'source': 'initial_visible_footprint'}

    def invalidate(self, identity):
        if identity in self.records:
            self.records[identity]['pose'] = None
            self.records[identity]['prediction'] = None

    def attach(self, identity, arm, reference_hand, current_hand, *, center, surface):
        """Only a visually confirmed grasp may establish a motion prediction.

        The original measurement remains timestamped; kinematics is not visual evidence.
        """
        if identity not in self.records:
            return
        transform = np.asarray(current_hand) @ np.linalg.inv(reference_hand)
        entry = self.records[identity]
        entry['holder'] = arm
        entry['prediction'] = {
            'center_xyz': transform[:3, :3] @ center + transform[:3, 3],
            'surface': np.asarray(surface) @ transform[:3, :3].T + transform[:3, 3],
            'source_frame': (entry.get('pose') or {}).get('frame'), 'kind': 'held_prediction'}
        feature = entry.get('contact_prediction')
        if feature is not None:
            feature['xyz_m'] = transform[:3, :3] @ feature['xyz_m'] + transform[:3, 3]
            if feature['normal'] is not None:
                feature['normal'] = transform[:3, :3] @ feature['normal']

    def observe_contact(self, identity, measurement):
        """Rebase a tracked contact on actual RGB geometry; keep its provenance."""
        if identity not in self.records or measurement.get('status') != 'measured':
            return
        entry = self.records[identity]
        entry['contact_measurement'] = dict(measurement)
        entry['contact_prediction'] = {'xyz_m': np.array(measurement['xyz_m']),
                                       'normal': (np.array(measurement['normal']) if measurement.get('normal') is not None else None),
                                       'source_step': measurement['step']}

    def advance(self, before, after, grips):
        """Propagate held instances; preserve static ones when only the camera moves."""
        for entry in self.records.values():
            arm, prediction = entry.get('holder'), entry.get('prediction')
            if arm is None or prediction is None:
                continue
            transform = after[arm] @ np.linalg.inv(before[arm])
            prediction['center_xyz'] = transform[:3, :3] @ prediction['center_xyz'] + transform[:3, 3]
            if prediction['surface'] is not None:
                prediction['surface'] = prediction['surface'] @ transform[:3, :3].T + transform[:3, 3]
            prediction['kind'] = 'held_prediction'
            feature = entry.get('contact_prediction')
            if feature is not None:
                feature['xyz_m'] = transform[:3, :3] @ feature['xyz_m'] + transform[:3, 3]
                if feature['normal'] is not None:
                    feature['normal'] = transform[:3, :3] @ feature['normal']
            # Native actions use opening fractions (0 closed, 1 open), not the
            # public API's CLOSE=1 / OPEN=-1 command convention.
            if grips.get(arm) is not None and grips[arm] > 0:
                entry['holder'] = None
                prediction['kind'] = 'release_prediction'

    def predict_target(self, target):
        """Return a search anchor, never relabel a prediction as a fresh observation."""
        from dataclasses import replace
        prediction = self.records.get(target.instance_id, {}).get('prediction')
        if prediction is None or prediction.get('surface') is None:
            return target
        return replace(target, center=tuple(prediction['center_xyz']), surface=prediction['surface'],
                       top_z=float(np.max(prediction['surface'][:, 2])))

    def invalidate_world(self):
        for record in self.records.values():
            record['pose'] = None


@dataclass
class InteractionState:
    reference: str
    instruction: str
    description: dict
    binding: dict
    target: object
    measurements: dict = field(default_factory=dict)
    measured_step: int = -1
    identity: str = "selected"
    stability: str = "unknown"
    holder: str | None = None
    local_feature: np.ndarray | None = None
    views_used: int = 0
    corrections_used: int = 0
    restages_used: int = 0
    rejected_views: set = field(default_factory=set)
    errors: list = field(default_factory=list)
    reason: str = "new_selection"
    contact: dict | None = None
    released_step: int | None = None
    reference_target: object | None = None
    last_hand: object | None = None
    entry_ready: bool = False
    approach_axis: object | None = None
    entry_observed: bool = False
    result_status: str = "not_verified"
    release_observations: list = field(default_factory=list)
    requires_restage: str | None = None
    continuation_goal: object | None = None
    continuation_assessment: str = "unknown"

    regrasp_origin: object | None = None
    terminal_reached: bool = False

    def invalidate(self, reason):
        self.measured_step = -1
        self.entry_ready = False
        self.reason = reason

    def consume(self, kind):
        field_name, limit = {"view": ("views_used", 3), "correction": ("corrections_used", 3),
                             "restage": ("restages_used", 1)}[kind]
        used = getattr(self, field_name)
        if used >= limit:
            return False
        setattr(self, field_name, used + 1)
        return True

    def observe_error(self, error):
        self.errors.append(float(error))
        # Two consecutive non-improving corrections; a new photograph alone is not progress.
        return len(self.errors) < 3 or not all(
            b >= a - .0005 for a, b in zip(self.errors[-3:-1], self.errors[-2:]))

    def receipt(self):
        return {"interaction": self.reference, "instruction": self.instruction,
                "binding": self.binding, "description": self.description, "identity": self.identity, "stability": self.stability,
                "holder": self.holder, "measured_step": self.measured_step, "reason": self.reason,
                "views_used": self.views_used, "corrections_used": self.corrections_used,
                "restages_used": self.restages_used, "contact": self.contact,
                "target": ({"query": self.target.query, "center_xyz_m": list(self.target.center),
                            "top_z_m": self.target.top_z} if self.target is not None else None),
                "features": self.measurements, "continuation_assessment": self.continuation_assessment, "result_status": self.result_status}


def select_mask(masks, point_rc):
    """A semantic pointing proposal must identify exactly one instance mask."""
    if point_rc is None:
        return None
    point = np.asarray(point_rc, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        return None
    selected = []
    for index, mask in enumerate(masks):
        r, c = np.rint(point).astype(int)
        if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and mask[r, c]:
            if not any(np.count_nonzero(mask & masks[j]) / max(1, np.count_nonzero(mask | masks[j])) > .9
                       for j in selected):
                selected.append(index)
    return selected[0] if len(selected) == 1 else None


def contact_margin(source, destination, *, margin=.002):
    """Conservative radial clearance, including independent point uncertainty."""
    if source.get("status") != "ok" or destination.get("status") != "ok":
        return None
    hole = source if source.get("kind") == "opening" else destination
    solid = destination if hole is source else source
    radius = hole.get("radius_m")
    solid_radius = solid.get("radius_m")
    if radius is None or solid_radius is None:
        return None
    sigma = float(np.linalg.norm([source.get("sigma_m", float("inf")),
                                 destination.get("sigma_m", float("inf"))]))
    return float(radius - solid_radius - margin - 2 * sigma)
