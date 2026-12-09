"""Small observation loop over the shared object state; no estimate fusion."""
from collections import deque
import json
import numpy as np

from .object_state import ObjectState, feature_id, measurement_record, object_id
from .perception_quality import observation_gain


def validate_options(options):
    if not isinstance(options, dict) or set(options)-{'memory', 'view_selection', 'max_age_steps'}:
        raise ValueError('unknown active_perception option')
    for key in ('memory', 'view_selection'):
        if type(options.get(key, True)) is not bool:
            raise ValueError(key + ' must be boolean')
    age = options.get('max_age_steps', 64)
    if type(age) is not int or not 1 <= age <= 512:
        raise ValueError('max_age_steps must be an integer in 1..512')


def view_score(view, points, initial_position):
    """Rank visible targets by parallax, image margin and camera travel."""
    if not points:
        return None
    points = np.asarray(points, float)
    r, c, depth = view.project(points)
    h, w = view.shape
    margin = np.minimum.reduce([r, c, h-1-r, w-1-c])
    if not np.isfinite([r, c, depth]).all() or np.min(depth) <= .06 or np.min(margin) < 20:
        return None
    old, new = initial_position-points, view.pos-points
    old /= np.maximum(np.linalg.norm(old, axis=1, keepdims=True), 1e-8)
    new /= np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-8)
    angle = np.degrees(np.arccos(np.clip(np.sum(old*new, axis=1), -1, 1)))
    # Extra baseline helps triangulation; extreme appearance changes do not.
    parallax = np.mean(np.minimum(angle, 30)/30)
    return float(1 + parallax + min(float(np.min(margin))/80, 1) - 2*np.linalg.norm(view.pos-initial_position))


class ActivePerception:
    def __init__(self, options, objects=None):
        validate_options(options)
        self.options = dict(options)
        self.objects = objects if objects is not None else ObjectState()
        self.attempts = deque(maxlen=12)

    def update(self, state, measured, step, hand=None):
        state.use_objects(self.objects)
        if measured.get('status') != 'observed' or measured.get('step') != step:
            return
        evidence = measured.get('evidence_id') or f'native-step:{step}'
        for role in ('source', 'destination'):
            identity = object_id(state, role)
            if identity is None:
                continue
            self.objects.ingest(measurement_record(measured.get(role, {}), instance=identity,
                feature_key=feature_id(state.description.get(role+'_feature', {})), step=step, evidence=evidence))
            surface = measured.get(role, {}).get('visible_surface')
            if surface is not None:
                self.objects.ingest(measurement_record(surface, instance=identity,
                    feature_key='visible:surface', step=step, evidence=evidence))

    def receipt(self, state, step, hand=None):
        state.use_objects(self.objects)
        identities = [object_id(state, role) for role in ('source', 'destination')]
        return dict(objects=self.objects.receipt(identities, step),
                    observation_attempts=list(self.attempts), next_observation=self.request(state, state.measurements))

    def after_action(self, state, observed, step, *, object_may_have_moved=True):
        state.use_objects(self.objects)
        identity = object_id(state, 'source')
        if object_may_have_moved:
            self.objects.invalidate_motion(identity, step)
        if observed is not None:
            self.objects.relation(identity, None, 'grasp', observed['status'], step,
                                  'verifier:' + str(step), holder=state.holder)

    def planning_points(self, state, measured, step, hand=None):
        points = []
        fresh = measured.get('status') == 'observed' and measured.get('step') == step
        for role in self.request(state, measured)['roles']:
            identity = object_id(state, role)
            current = measured.get(role, {}) if fresh else {}
            choices = [current, current.get('visible_surface', {}), *current.get('constraints', [])]
            reading = next((c for c in choices if c.get('status') == 'ok' and c.get('xyz_m') is not None), None)
            if reading is None and self.options.get('memory', True):
                reading = self.objects.latest(identity, feature_id(state.description.get(role+'_feature', {})),
                                              step, self.options.get('max_age_steps', 64))
                if reading is None:
                    reading = self.objects.latest(identity, 'visible:surface', step,
                                                  self.options.get('max_age_steps', 64))
                if reading is None:
                    reading = self.objects.latest(identity, 'visible:tracked', step,
                                                  self.options.get('max_age_steps', 64))
            if reading is not None and reading.get('xyz_m') is not None:
                points.append(np.asarray(reading['xyz_m']))
                continue
            prediction = self.objects.records.get(identity, {}).get('prediction')
            target = state.target if role == 'source' else state.reference_target
            if prediction is not None:
                points.append(np.asarray(prediction['center_xyz']))
            elif target is not None:
                points.append(np.asarray(hand.tcp_pos if role == 'source' and state.holder and hand is not None else target.center))
        return points

    def request(self, state, measured):
        if state.holder and state.identity != 'confirmed':
            kind, roles = 'held_identity', ['source']
        elif state.released_step is not None:
            kind, roles = 'released_relation', ['source', 'destination']
        else:
            kind = 'visible_geometry'
            roles = [r for r in ('source', 'destination') if (r == 'source' or state.reference_target is not None)
                     and measured.get(r, {}).get('status') != 'ok'] or ['source']
            # One target per close-up. If its question was already attempted,
            # another missing target can use the next observation.
            tried = [r for a in self.attempts for r in a['request']['roles']]
            roles = [min(roles, key=tried.count)]
        identity = object_id(state, 'source')
        # Empty-arm withdrawal changes the camera, not the release event.
        # It must not grant another automatic look at the same support relation.
        motion_step = (state.released_step if state.released_step is not None else
                       self.objects.records.get(identity, {}).get('motion_step', -1))
        return dict(kind=kind, roles=roles, instance_id=identity,
                    reference_id=object_id(state, 'destination'),
                    features=[feature_id(state.description.get(r+'_feature', {})) for r in roles],
                    motion_step=motion_step)

    def question(self, state, measured):
        return json.dumps(self.request(state, measured), sort_keys=True)

    def attempted(self, question):
        return any(a['question'] == question for a in self.attempts)

    def view_score(self, state, view, points, initial_position, question, hypotheses=()):
        if self.attempted(question):
            return None
        return view_score(view, [*points, *hypotheses], np.asarray(initial_position))

    def note_view(self, state, view, before, after, question, points, identity_before):
        change = observation_gain(before, after)
        record = dict(question=question, request=json.loads(question),
                      useful=bool(change['observed_gain'] > 0 or
                                  identity_before != 'confirmed' and state.identity == 'confirmed'),
                      observed_gain=change['observed_gain'], quality_change=change)
        self.attempts.append(record)
        return record
