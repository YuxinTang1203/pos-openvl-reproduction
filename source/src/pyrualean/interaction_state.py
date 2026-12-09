"""Finite, instance-bound state and budgets for a local physical interaction."""
from dataclasses import dataclass, field

import numpy as np


from .object_state import ObjectState as InstanceGeometry


@dataclass
class InteractionState:
    reference: str
    instruction: str
    description: dict
    binding: dict
    target: object
    measurements: dict = field(default_factory=dict)
    measured_step: int = -1
    _identity: str = "selected"
    _stability: str = "unknown"
    _holder: str | None = None
    _objects: object | None = field(default=None, repr=False)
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

    def use_objects(self, objects):
        if self._objects is objects:
            return
        from .object_state import object_id
        identity = object_id(self, 'source')
        if identity not in objects.records:
            objects.ensure(identity).update(identity=self._identity, holder=self._holder, stability=self._stability)
        self._objects = objects

    def object_record(self):
        from .object_state import object_id
        return self._objects.ensure(object_id(self, 'source')) if self._objects is not None else None

    @property
    def identity(self):
        record = self.object_record()
        return record['identity'] if record is not None else self._identity

    @identity.setter
    def identity(self, value):
        record = self.object_record()
        if record is None:
            self._identity = value
        else:
            record['identity'] = value

    @property
    def holder(self):
        record = self.object_record()
        return record['holder'] if record is not None else self._holder

    @holder.setter
    def holder(self, value):
        record = self.object_record()
        if record is None:
            self._holder = value
        else:
            record['holder'] = value

    @property
    def stability(self):
        record = self.object_record()
        return record['stability'] if record is not None else self._stability

    @stability.setter
    def stability(self, value):
        record = self.object_record()
        if record is None:
            self._stability = value
        else:
            record['stability'] = value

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
                "target": ({"instance_id": getattr(self.target, "instance_id", None), "query": self.target.query, "center_xyz_m": list(self.target.center),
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
