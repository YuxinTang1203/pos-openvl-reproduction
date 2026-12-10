"""One instance store for identity, observations, motion prediction and verification.

The latest accepted observation replaces the previous estimate; nothing is
smoothed or fused. Unknown readings retain the last reliable observation at its
original time. Native geometry and functional parts use this same store.
"""
from collections import OrderedDict, deque
from copy import deepcopy
from hashlib import sha256
import json
import numpy as np


def object_id(state, role):
    target = state.target if role == 'source' else state.reference_target
    identity = getattr(target, 'instance_id', None)
    if identity:
        return str(identity)
    # Fallback is an explicit selection, never a text/category or XYZ match.
    if role == 'destination':
        if target is None:
            return None
        return f'unassociated-reference:{state.reference}:{id(target)}'
    binding = {k: v for k, v in state.binding.items() if k != 'source_step'}
    return 'binding:' + sha256(json.dumps(binding or {'reference': state.reference}, sort_keys=True).encode()).hexdigest()[:20]


def feature_id(description):
    # Relation and instruction are deliberately absent. Different extents and
    # descriptions are not interchangeable unless an explicit adapter maps them.
    value = {k: description[k] for k in ('kind', 'description', 'extent') if k in description}
    return 'part:' + json.dumps(value, sort_keys=True, ensure_ascii=False)


def measurement_record(feature, *, instance, feature_key, step, evidence, method=None):
    result = deepcopy(feature)
    result.setdefault('status', 'unknown')
    if result['status'] == 'measured':
        result['source_status'], result['status'] = 'measured', 'ok'
    result.setdefault('covariance_m2', None)
    result.setdefault('uncertainty_model', 'upstream_estimate' if feature.get('covariance_m2') is not None else 'not_calibrated')
    result.update(instance_id=instance, feature_id=feature_key, observed_step=step,
                  evidence_id=evidence, frame='world', method=method or feature.get('method', 'functional_geometry'),
                  geometry_kind=feature.get('geometry_kind', feature.get('kind', 'point')),
                  observability=feature.get('observability', 'visible' if result['status'] == 'ok' else 'unknown'))
    result['usable_for_success'] = False
    return result


class ObjectState:
    def __init__(self):
        self.records = {}
        self.bindings = {}
        self.selected = None

    def ensure(self, identity):
        if identity is None:
            return None
        return self.records.setdefault(identity, dict(instance_id=identity, shape=None, pose=None,
            features=OrderedDict(), prediction=None, verification={}, identity='selected',
            holder=None, stability='unknown', motion_step=-1))

    def adaptive_observation(self, identity, measurement, frames, reference, step):
        entry = self.ensure(identity)
        previous = entry.get('adaptive', {})
        status = 'VALID' if reference is not None and len(frames) >= 2 else 'PARTIAL'
        if measurement.get('identity_ambiguous'):
            status = 'AMBIGUOUS'
        elif not measurement.get('found'):
            status = 'LOST'
        attachment = previous.get('attachment', 'FREE')
        if attachment not in ('FREE', 'HELD_VERIFIED'):
            attachment = 'UNKNOWN'
        entry['adaptive'] = dict(version=previous.get('version', 0) + 1, source_step=step,
            status=status, attachment=attachment, attachment_arm=previous.get('attachment_arm'),
            measurement=measurement, frames=frames,
            reference=reference, local=None)
        return entry['adaptive']

    def adaptive_local(self, identity, evidence):
        entry = self.records[identity]['adaptive']
        entry['local'] = evidence
        if evidence['status'] == 'ok':
            entry['version'] += 1

    def adaptive_invalidate(self, *, reason, identity=None, attachment=None, attachment_arm=None):
        for key, entry in self.records.items():
            state = entry.get('adaptive')
            if state is None or (identity is not None and key != identity):
                continue
            updated = attachment if attachment is not None else state['attachment']
            arm = None if updated == 'FREE' else attachment_arm or state.get('attachment_arm')
            if state['status'] != 'STALE' or state['attachment'] != updated or state.get('attachment_arm') != arm:
                state.update(version=state['version'] + 1, status='STALE',
                             attachment=updated, attachment_arm=arm, invalid_reason=reason)

    def ingest(self, reading):
        obj = self.ensure(reading['instance_id'])
        if obj is None:
            return False
        key = reading['feature_id']
        feature = obj['features'].setdefault(key, dict(current=None, last_reliable=None, seen=deque(maxlen=16)))
        current = feature['current']
        if current is not None and (reading['observed_step'] < current['observed_step'] or
                                   reading['evidence_id'] in feature['seen']):
            return False
        feature['current'] = deepcopy(reading)
        feature['seen'].append(reading['evidence_id'])
        if reading['status'] == 'ok':
            feature['last_reliable'] = feature['current']
        obj['features'].move_to_end(key)
        while len(obj['features']) > 24:
            obj['features'].popitem(last=False)

        return True

    def latest(self, identity, key, step, max_age=64):
        obj = self.records.get(identity, {})
        reading = obj.get('features', {}).get(key, {}).get('last_reliable')
        if reading is None or not 0 <= step-reading['observed_step'] <= max_age:
            return None
        if reading['observed_step'] < obj.get('motion_step', -1):
            return None
        return reading

    def invalidate_motion(self, identity, step):
        obj = self.ensure(identity)
        if obj is not None:
            obj['motion_step'] = step

    def reference_view(self, identity, step, camera=None, max_age=64):
        """Latest view per camera, conditional on no known instance motion."""
        obj = self.records.get(identity, {})
        views = obj.get('reference_views', {})
        previous = (views.get(camera) if camera is not None else
                    max(views.values(), key=lambda v: v['step'], default=None))
        if (obj.get('holder') is not None or previous is None
                or previous['motion_step'] != obj.get('motion_step', -1)
                or not 0 < step-previous['step'] <= max_age):
            return None
        return previous

    def reference_candidates(self, identity, step, camera, max_age=64):
        """At most three causal keyframes; all expire on instance motion."""
        obj = self.records.get(identity, {})
        latest = obj.get('reference_views', {}).get(camera)
        if latest is None or obj.get('holder') is not None:
            return []
        return [frame for frame in [latest, *latest.get('history', [])]
                if frame['motion_step'] == obj.get('motion_step', -1)
                and 0 < step-frame['step'] <= max_age]

    def retain_view(self, identity, step, camera, frame, evidence_id):
        obj = self.ensure(identity)
        if obj is None or obj.get('holder') is not None:
            return
        views = obj.setdefault('reference_views', OrderedDict())
        previous = views.get(camera)
        history = [] if previous is None else previous.get('history', [])
        if previous is not None and previous['step'] != step:
            history = [{k:v for k,v in previous.items() if k != 'history'}, *history][:2]
        views[camera] = dict(step=step, camera=camera,
            motion_step=obj['motion_step'], evidence_id=evidence_id,
            view=frame['view'], rgb=np.array(frame['rgb'], copy=True), mask=np.array(frame['mask'], copy=True),
            history=history)
        views.move_to_end(camera)
        while len(views) > 3:
            views.popitem(last=False)

    def retain_anchors(self, identity, measurement, frames, step, evidence_id):
        """Keep measured material points and their current image identities."""
        obj = self.ensure(identity)
        if obj is None:
            return
        anchors = obj.setdefault('tracked_anchors', OrderedDict())
        for camera, frame in frames.items():
            if camera.startswith('previous:'):
                continue
            points, pixels, ids = [], [], []
            for index, point in enumerate(measurement.get('constraints', [])):
                if point.get('status') != 'ok' or point.get('geometry_kind') != 'point' or camera not in point.get('cameras', []):
                    continue
                side = point['cameras'].index(camera)
                rc = point.get('source_rc' if side == 0 else 'target_rc')
                if rc is None or pixels and np.min(np.linalg.norm(np.asarray(pixels)-rc, axis=1)) < 2.:
                    continue
                points.append(point['xyz_m']); pixels.append(rc)
                ids.append(f'{identity}:{evidence_id[:12]}:{index}')
                if len(points) == 64:
                    break
            if points:
                anchors[camera] = dict(reference_step=step, step=step, evidence_id=evidence_id,
                    ids=ids, xyz_reference_m=np.array(points), pixels_rc=np.array(pixels),
                    visible=np.ones(len(points), bool), rgb=np.array(frame['rgb'], copy=True),
                    view=frame.get('view'), reference_view=frame.get('view'),
                    reference_pixels_rc=np.array(pixels), allow_static=obj['holder'] is None)
                anchors.move_to_end(camera)
            elif anchors.get(camera, {}).get('step') != step:
                # No depth yet: the selected visible material can still be
                # tracked through the next open-hand camera motion.
                import cv2
                inner = cv2.erode(np.asarray(frame['mask'], np.uint8), np.ones((3,3), np.uint8)).astype(bool)
                pixels = np.argwhere(inner)
                if len(pixels):
                    pixels = pixels[np.linspace(0, len(pixels)-1, min(64,len(pixels))).astype(int)]
                    anchors[camera] = dict(reference_step=step, step=step, evidence_id=evidence_id,
                        ids=[f'{identity}:{evidence_id[:12]}:{camera}:{i}' for i in range(len(pixels))],
                        xyz_reference_m=np.full((len(pixels),3),np.nan), pixels_rc=pixels.astype(float),
                        visible=np.ones(len(pixels),bool), rgb=np.array(frame['rgb'],copy=True),
                        view=frame['view'], reference_view=frame['view'],
                        reference_pixels_rc=pixels.astype(float), allow_static=obj['holder'] is None)
                    anchors.move_to_end(camera)
        while len(anchors) > 3:
            anchors.popitem(last=False)

    def relation(self, identity, reference, kind, status, step, evidence, **details):
        obj = self.ensure(identity)
        if obj is None:
            return
        record = dict(instance_id=identity, reference_id=reference, kind=kind, status=status,
                      observed_step=step, evidence_id=evidence, **details)
        previous = obj['verification'].get((kind, reference))
        if previous is None or step >= previous['observed_step']:
            obj['verification'][(kind, reference)] = record
        return record

    def receipt(self, identities, step):
        result = []
        for identity in dict.fromkeys(identities):
            obj = self.records.get(identity)
            if obj is None:
                continue
            features = []
            for value in obj['features'].values():
                current, reliable = value['current'], value['last_reliable']
                if current is None:
                    continue
                reading = deepcopy(current)
                fresh = reading['observed_step'] == step and reading['observed_step'] >= obj['motion_step']
                reading['temporal_status'] = 'current' if fresh else 'historical'
                reading['actionable'] = bool(fresh and reading.get('actionable', False))
                if reliable is not None and reliable is not current:
                    reading['last_reliable'] = {k: reliable[k] for k in
                        ('observed_step', 'xyz_m', 'sigma_m', 'geometry_kind') if k in reliable}
                features.append(reading)
            prediction = obj['prediction']
            public_prediction = None if prediction is None else dict(status='predicted',
                xyz_m=np.asarray(prediction['center_xyz']).tolist(), method=prediction['kind'],
                observed_step=(prediction.get('source_frame') or [None])[0],
                prediction_step=prediction.get('step'), usable_for_contact=False, usable_for_success=False)
            verification = []
            for v in obj['verification'].values():
                fresh = v['observed_step'] == step and v['observed_step'] >= obj['motion_step']
                verification.append(dict(v, temporal_status='current' if fresh else 'historical',
                    usable_for_success=fresh and v['status'] in ('confirmed', 'relation_confirmed')))
            result.append(dict(instance_id=identity, identity=obj['identity'], holder=obj['holder'],
                               prediction=public_prediction, features=features, verification=verification))
        return result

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
        self.ensure(identity)
        self.bindings[key] = identity
        return identity

    def prior(self, identity, frame):
        pose = self.records[identity]['pose']
        return pose['native_height'] if pose is not None and pose['native_source_frame'] == frame else None

    def observe(self, identity, frame, measurement, geometry, *, surface=None):
        record = self.records[identity]
        if measurement['views'] < 2 or geometry is None:
            return
        pose = dict(native_source_frame=frame, center_xyz=list(geometry['center_xyz']),
                    top_z=geometry['top_z'],
                    native_height=(float(measurement['height_m']), measurement['kind'], measurement['match']))
        accepted = self.ingest(measurement_record(dict(status='ok', geometry_kind='envelope',
            **pose, actionable=False, assumptions=['native silhouette geometry']),
            instance=identity, feature_key='native:visible_extent', step=frame[0],
            evidence='native:' + repr(frame), method='native_silhouette_geometry'))
        if not accepted:
            return
        record['pose'] = record['features']['native:visible_extent']['last_reliable']
        record['prediction'] = {'center_xyz': np.array(geometry['center_xyz']),
                                'surface': None if surface is None else np.array(surface, copy=True),
                                'source_frame': frame, 'kind': 'visual_measurement', 'step': frame[0]}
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
        entry['identity'] = 'confirmed'
        entry['prediction'] = {
            'center_xyz': transform[:3, :3] @ center + transform[:3, 3],
            'surface': np.asarray(surface) @ transform[:3, :3].T + transform[:3, 3],
            'source_frame': (entry.get('pose') or {}).get('native_source_frame'), 'kind': 'held_prediction',
            'step': entry.get('motion_step', -1)}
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
        self.ingest(measurement_record({**measurement, 'geometry_kind': 'point'},
            instance=identity, feature_key='native:contact_patch', step=measurement['step'],
            evidence='native-contact:' + str(measurement['step']), method='native_contact_geometry'))
        entry['contact_prediction'] = {'xyz_m': np.array(measurement['xyz_m']),
                                       'normal': (np.array(measurement['normal']) if measurement.get('normal') is not None else None),
                                       'source_step': measurement['step']}

    def advance(self, before, after, grips, *, step=None):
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
            if step is not None:
                prediction['step'] = step
                if not np.allclose(transform, np.eye(4), atol=1e-6):
                    entry['motion_step'] = step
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
