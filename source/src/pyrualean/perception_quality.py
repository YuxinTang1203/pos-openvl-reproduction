"""Coverage metrics; never confuse accepted geometry with ground-truth accuracy."""
import numpy as np
from functools import wraps


def record_observation(source):
    """Send old and new observation operations to the same event recorder."""
    def decorate(method):
        @wraps(method)
        def recorded(self, *args, **kwargs):
            phases = (self if hasattr(self, 'record_observation') else
                      getattr(self, 'phases', None) or getattr(getattr(self, 'recovery', None), 'phases', None))
            if not callable(getattr(phases, 'record_observation', None)):
                return method(self, *args, **kwargs)
            return phases.record_observation(source, lambda: method(self, *args, **kwargs))
        return recorded
    return decorate


def accepted_native_measurements(result):
    """Count returned measurements, without calling predictions or images geometry."""
    from dataclasses import asdict, is_dataclass
    if is_dataclass(result):
        result = asdict(result)
    if isinstance(result, dict):
        if result.get('status') == 'measured' and any(result.get(k) is not None for k in
                ('xyz_m', 'center_xyz_m', 'surface_z_m')):
            return 1
        if (result.get('found') and result.get('center_xyz') is not None and (result.get('views') or 0) >= 2
                or result.get('surface') == 'object' and (result.get('views') or 0) >= 2
                and not result.get('height_guess')):
            return 1
        return sum(accepted_native_measurements(result.get(k)) for k in
                   ('measurements', 'observation', 'perception', 'contact_measurement'))
    if isinstance(result, (list, tuple)):
        return sum(accepted_native_measurements(value) for value in result)
    return 0


def quality(packet):
    result = dict(visible_points=0, local_planes=0, functional_parts=0, associated_views=0,
                  geometry_uncertainty=0., association_accuracy=None, metric_accuracy_m=None)
    if packet.get('status') != 'observed':
        return result
    result['associated_views'] = sum(bool(r.get('matched')) for camera in packet.get('association', {}).values()
                                     for r in camera.values())
    for role in ('source', 'destination', 'grasp'):
        feature = packet.get(role, {})
        constraints = feature.get('constraints', [])
        points = []
        for value in [feature, *constraints]:
            if value.get('status') != 'ok':
                continue
            kind = value.get('geometry_kind', value.get('kind', 'point'))
            if kind == 'plane':
                result['local_planes'] += 1
            xyz = value.get('xyz_m')
            if xyz is not None and not any(np.linalg.norm(np.subtract(xyz,p)) < 1e-5 for p in points):
                points.append(xyz)
                result['geometry_uncertainty'] += float(value.get('sigma_m', .008))
        result['visible_points'] += len(points)
        result['functional_parts'] += int(role != 'grasp' and feature.get('status') == 'ok'
                                          and feature.get('actionable', True)
                                          and feature.get('geometry_kind', feature.get('kind')) == feature.get('kind'))
    return result


def observation_gain(before, after):
    old, new = quality(before), quality(after)
    fresh = (after.get('status') == 'observed' and after.get('step', -1) > before.get('step', -1)
             and after.get('evidence_id') is not None and after.get('evidence_id') != before.get('evidence_id'))
    gain = sum(new[k]-old[k] for k in ('visible_points', 'local_planes', 'functional_parts')) if fresh else 0
    return dict(fresh_evidence=fresh, observed_gain=gain, before=old, after=new)
