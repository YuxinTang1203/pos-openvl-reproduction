"""Bounded, provenance-preserving perception state. No robot/model calls."""
from collections import deque
from dataclasses import dataclass
import copy
import hashlib
import json
import numpy as np

STAGES = ("shadow", "geometry", "views", "servo", "relations")


def validate_config(options):
    if not isinstance(options, dict) or set(options) - {"stage", "max_records", "max_age_steps", "matcher"}:
        raise ValueError("invalid perception_belief options")
    if options.get("stage", "shadow") not in STAGES:
        raise ValueError("invalid perception_belief stage")
    if 'matcher' in options:
        model = options['matcher']
        if (not isinstance(model, dict) or set(model) - {'repo','checkpoint','sample_stride','max_calls'}
                or any(not isinstance(model.get(k), str) or not model[k].strip()
                       for k in ('repo','checkpoint'))):
            raise ValueError('matcher requires explicit local repo and checkpoint paths')
        for key, default in (('sample_stride',4),('max_calls',32)):
            if type(model.get(key,default)) is not int or not 1 <= model.get(key,default) <= 128:
                raise ValueError('invalid matcher '+key)
        if options.get('stage','shadow') == 'shadow':
            raise ValueError('shadow cannot load a learned matcher')
    for name, default in (("max_records", 128), ("max_age_steps", 8)):
        value = options.get(name, default)
        if type(value) is not int or not 1 <= value <= 4096:
            raise ValueError(name + " must be a bounded positive integer")


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


@dataclass(frozen=True)
class Evidence:
    instance: str
    step: int
    kind: str
    source: str
    payload: dict


class EvidenceLedger:
    """A repeated measurement is one piece of evidence, not another vote."""
    def __init__(self, max_records=128):
        self.records = deque(maxlen=max_records)
        self.keys = set()

    def add(self, instance, step, kind, source, payload):
        data = plain(copy.deepcopy(payload))
        key = (str(instance), int(step), str(kind), str(source),
               hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest())
        if key in self.keys:
            return False
        if len(self.records) == self.records.maxlen:
            self.keys.remove(self.records[0][0])
        self.records.append((key, Evidence(str(instance), int(step), str(kind), str(source), data)))
        self.keys.add(key)
        return True

    def recent(self, instance):
        return [plain(vars(record)) for _, record in self.records if record.instance == instance]


class PerceptionBelief:
    def __init__(self, options):
        validate_config(options)
        self.options = dict(options)
        self.stage = options.get("stage", "shadow")
        self.ledger = EvidenceLedger(options.get("max_records", 128))
        self.cache = {}
        self.instances = {}
        self._matcher = None

    @property
    def matcher(self):
        config = self.options.get('matcher')
        if config is None:
            return None
        if self._matcher is None:
            from .mast3r_geometry import Mast3rMatcher
            self._matcher = Mast3rMatcher(config['repo'],config['checkpoint'],
                                          sample_stride=config.get('sample_stride',4))
            self._matcher.max_calls = config.get('max_calls',32)
        return self._matcher

    def enabled(self, stage):
        return STAGES.index(self.stage) >= STAGES.index(stage)

    @staticmethod
    def key(state, step):
        # Same native instant can contain several bindings or requested features.
        return (state.reference, int(step),
                json.dumps(plain(state.binding), sort_keys=True),
                json.dumps(plain(state.description), sort_keys=True))

    def record(self, state, step, kind, payload, source="public_rgb"):
        return self.ledger.add(state.reference, step, kind, source, payload)

    def identity(self, state, step, reading, source="lift"):
        memory=self.instances.setdefault(state.reference,{})
        window=memory.setdefault('identity',IdentityWindow(self.options.get('max_age_steps',8)))
        decision=window.update(step,reading,source)
        self.record(state,step,'identity',decision,source)
        return decision

    def receipt(self, state):
        memory = self.instances.get(state.reference, {})
        tracks = {name: {'frame': entry['frame'], **entry['track'].receipt(entry['track'].predicted_step)}
                  for name, entry in memory.get('tracks', {}).items()}
        progress = memory['relations'].receipt() if 'relations' in memory else None
        surfaces = {}
        for role in ('surface','support'):
            surface = memory.get(role)
            if surface is not None:
                surfaces[role] = plain({k:surface[k] for k in (
                    'status','reason','step','normal','sigma_m','conditions','source','capabilities','uncertainty_scope')
                    if k in surface})
                surfaces[role]['visible_landmarks_m'] = plain(surface.get('points', [])[:12])

        return {"stage": self.stage, "instance": state.reference,
                "evidence": self.ledger.recent(state.reference)[-8:], "features": tracks, "progress": progress, "local_geometry": surfaces}


class IdentityWindow:
    """Bounded competing explanations; unknown is absence of evidence."""
    def __init__(self, max_age=8):
        self.max_age = max_age
        self.readings = deque(maxlen=12)

    def update(self, step, reading, source="lift"):
        # Each verifier/instant supplies at most one vote, even across retries.
        key=(int(step),str(source))
        self.readings=deque((r for r in self.readings if r[0]!=key),maxlen=12)
        if reading.get('status') in ('confirmed','stationary','wrong','co_moving'):
            self.readings.append((key, copy.deepcopy(reading)))
        return self.verdict(step)

    def verdict(self, step):
        readings=[r for (time,_),r in self.readings if 0<=step-time<=self.max_age]
        hypotheses={'carried':0,'stationary':0,'wrong_object':0,'support_co_motion':0}
        for r in readings:
            key={'confirmed':'carried','stationary':'stationary','wrong':'wrong_object',
                 'co_moving':'support_co_motion'}[r['status']]
            hypotheses[key]+=1
            if r.get('support_co_motion') is True:
                hypotheses['support_co_motion']+=1
        active=[k for k,v in hypotheses.items() if v]
        if len(active)==1 and active[0]=='carried':
            status='confirmed'
        elif len(active)==1 and active[0]=='stationary':
            status='stationary'
        else:
            status='unknown'
        return {'status':status,'hypotheses':hypotheses,
                'independent_observations':len(readings),'conflict':len(active)>1}




def uncertainty(measured):
    """Operational uncertainty score, not a calibrated probability."""
    return sum(1. if measured.get(k,{}).get('status')!='ok'
               else min(1.,float(measured[k].get('sigma_m',.008))/.02)
               for k in ('source','destination'))


def decision_view_score(view, points, measured, initial_tcp, *, identity=False, failed_rays=()):
    points=np.asarray(points,float)
    rows,cols,depth=view.project(points)
    if not np.isfinite(np.r_[rows,cols,depth]).all() or np.min(depth)<.06:
        return None
    if np.min(np.r_[rows,cols,view.shape[0]-1-rows,view.shape[1]-1-cols])<15:
        return None
    ray=view.pos-points.mean(0)
    ray/=np.linalg.norm(ray)
    if any(np.dot(ray,old)>np.cos(np.deg2rad(8)) for old in failed_rays):
        return None
    distance=float(np.linalg.norm(view.pos-np.asarray(initial_tcp)))
    if identity and len(points)>=2:
        # Distinguish two physical location hypotheses, both kept in view.
        pixels=np.c_[rows,cols]
        gain=min(3.,float(np.max(np.linalg.norm(pixels[:,None]-pixels[None,:],axis=-1)))/30.)
    else:
        # Information about relative translation perpendicular to a contact axis.
        source,destination=(measured.get(k,{}) for k in ('source','destination'))
        axis=destination.get('axis')
        direction=np.asarray(axis if axis is not None else [0.,0.,1.],float)
        direction/=max(np.linalg.norm(direction),1e-9)
        basis=np.eye(3)-np.outer(direction,direction)
        gains=[]
        for direction in basis:
            rr,cc,_=view.project(points+.003*direction)
            gains.append(float(np.mean(np.hypot(rr-rows,cc-cols))))
        gain=min(3.,sum(gains)/6.)*(.5+uncertainty(measured)/2.)
    return gain-.5*distance


def note_view(self, state, view, before, after):
    memory=self.instances.setdefault(state.reference,{})
    ray=np.asarray(view.pos)-np.asarray(state.target.center)
    ray/=max(np.linalg.norm(ray),1e-9)
    gain=uncertainty(before)-uncertainty(after)
    if gain<=.02:
        failed=memory.setdefault('failed_view_rays',[])
        failed.append(ray)
        del failed[:-8]
    return {'question':'identity' if state.identity!='confirmed' else 'relative_geometry',
            'uncertainty_before':uncertainty(before),'uncertainty_after':uncertainty(after),
            'observed_gain':gain,'useful':gain>.02}


class FeatureTrack:
    """Small-window state estimator with explicit observation and prediction ages."""
    def __init__(self):
        self.xyz=None
        self.covariance=None
        self.observed_step=-1
        self.predicted_step=-1
        self.pending=None

    def predict(self,step):
        if self.xyz is not None and step>self.predicted_step:
            self.covariance += np.eye(3)*min(.05,.001*(step-self.predicted_step))**2
            self.predicted_step=step

    def observe(self,xyz,sigma,step):
        xyz=np.asarray(xyz,float)
        if xyz.shape!=(3,) or not np.isfinite(xyz).all() or not np.isfinite(sigma) or sigma<=0:
            raise ValueError('finite feature and positive sigma required')
        if step<self.predicted_step:
            raise ValueError('out-of-order feature')
        self.predict(step)
        if step==self.observed_step:
            return 'duplicate'
        noise=np.eye(3)*sigma**2
        if self.xyz is None:
            self.xyz,self.covariance=xyz.copy(),noise.copy()
        else:
            residual=xyz-self.xyz
            score=float(residual@np.linalg.solve(self.covariance+noise,residual))
            if score>16.3:
                # A real scene change needs two distinct consistent measurements.
                if self.pending is None or step==self.pending[0] or np.linalg.norm(xyz-self.pending[1])>3*sigma:
                    self.pending=(step,xyz.copy())
                    return 'conflict'
                self.xyz,self.covariance=xyz.copy(),noise.copy()
            else:
                gain=self.covariance@np.linalg.inv(self.covariance+noise)
                self.xyz+=gain@residual
                # Joseph form preserves positive semidefiniteness numerically.
                a=np.eye(3)-gain
                self.covariance=a@self.covariance@a.T+gain@noise@gain.T
        self.pending=None
        self.observed_step=self.predicted_step=step
        return 'observed'

    def receipt(self,step):
        self.predict(step)
        return {'xyz_m':None if self.xyz is None else self.xyz.tolist(),
                'covariance_m2':None if self.covariance is None else self.covariance.tolist(),
                'observed_step':self.observed_step,'prediction_step':self.predicted_step,
                'status':'observed' if step==self.observed_step else 'predicted'}


def filter_features(belief,state,step,measured,hand=None):
    memory=belief.instances.setdefault(state.reference,{})
    result=copy.deepcopy(measured)
    tracks=memory.setdefault('tracks',{})
    rotation=translation=None
    if hand is not None:
        from .hosts import robodojo_kinematics as kin
        rotation=kin.rot_from_quat(hand.eef_quat);translation=np.asarray(hand.tcp_pos)
    frame=('hand',state.holder) if state.holder and hand is not None else ('world',None)
    for name in ('source','destination'):
        feature=result.get(name,{})
        if feature.get('status')!='ok':
            continue
        source_frame=frame if name=='source' else ('world',None)
        entry=tracks.get(name)
        if entry is None or entry['frame']!=source_frame:
            entry={'frame':source_frame,'track':FeatureTrack()}
            tracks[name]=entry
        xyz=np.asarray(feature['xyz_m'])
        if source_frame[0]=='hand':
            xyz=rotation.T@(xyz-translation)
        track=entry['track']
        status=track.observe(xyz,max(.002,float(feature.get('sigma_m',.004))),step)
        feature['temporal']=track.receipt(step)
        if status=='conflict':
            feature.update(status='unknown',reason='temporal_measurement_conflict')
        else:
            value=track.xyz
            if source_frame[0]=='hand':
                value=rotation@value+translation
            feature['raw_xyz_m']=feature['xyz_m']
            feature['xyz_m']=value.tolist()
            feature['sigma_m']=float(np.sqrt(np.max(np.linalg.eigvalsh(track.covariance))))
    return result


def bounded_correction(current,target,source,destination,axis,max_shift=.010):
    """Correct lateral error only; axial transit stays with the existing planner."""
    current,target=np.asarray(current,float),np.asarray(target,float)
    axis=np.asarray(axis,float);axis/=np.linalg.norm(axis)
    delta=target-current
    lateral=delta-axis*np.dot(delta,axis)
    sigma=float(np.hypot(source.get('sigma_m',.004),destination.get('sigma_m',.004)))
    error=np.linalg.norm(lateral)
    if not np.isfinite(error) or not np.isfinite(sigma):
        return {'status':'unknown','reason':'invalid_relative_uncertainty'}
    if error<=2*sigma:
        return {'status':'observe','reason':'correction_below_uncertainty'}
    # More conservative at low signal-to-noise ratio.
    gain=float(np.clip(1.-2*sigma/error,.2,.8))
    shift=lateral*min(gain,max_shift/max(error,1e-9))
    return {'status':'correct','xyz_m':(current+shift).tolist(),'gain':gain,
            'error_m':float(error),'sigma_m':sigma}


class RelationSequence:
    """Ordered, source-stamped positive evidence; commands cannot satisfy predicates."""
    def __init__(self, predicates):
        self.predicates=tuple(predicates)
        self.accepted=[]
        self.revoked=False
        self.acknowledged=False

    @property
    def complete(self):
        return not self.revoked and len(self.accepted)==len(self.predicates)

    def observe(self,name,step,*,supported,source,contradiction=False):
        if not source or source in ('command','prediction','executor_text'):
            return False
        if contradiction:
            if name in self.predicates:
                index=self.predicates.index(name)
                self.accepted=self.accepted[:index]
                self.revoked=True
                self.acknowledged=False
            return False
        if not supported or self.complete:
            return False
        if name!=self.predicates[len(self.accepted)]:
            return False
        if self.accepted and step<self.accepted[-1]['step']:
            return False
        self.revoked=False
        self.accepted.append({'predicate':name,'step':int(step),'source':source})
        return True

    def receipt(self):
        return {'complete':self.complete,'revoked':self.revoked,
                'acknowledged':self.acknowledged,'evidence':list(self.accepted),
                'next':None if self.complete else (self.predicates[len(self.accepted)]
                        if len(self.accepted)<len(self.predicates) else 'revalidate')}


def relation_monitor(belief,state):
    memory=belief.instances.setdefault(state.reference,{})
    if 'relations' not in memory:
        regrasp=state.description.get('terminal_regrasp_lift_m')
        relation=state.description.get('relation')
        if regrasp:
            predicates=('opened','withdrawn','stable_support','closed','carried','support_static')
        elif relation=='lift':
            predicates=('closed','carried')
        elif relation=='align':
            predicates=('closed','carried','aligned')
        else:
            predicates=('opened','withdrawn','stable_support')
        memory['relations']=RelationSequence(predicates)
        memory['goal_relation']=relation
    return memory['relations']


def update_relations(belief,state,step,hand,release_hand=None,observed=None,closed=False):
    monitor=relation_monitor(belief,state)
    memory=belief.instances[state.reference]
    if closed and hand.gripper<.9:
        before=memory.get('object_observation')
        if before and before[0]==step and before[1].get('motion',{}).get('status')=='measured':
            memory['regrasp_object_origin']=np.asarray(before[1]['motion']['current_center'])
        monitor.observe('closed' ,step,supported=True,source='public_gripper_state')
    if state.released_step is not None and hand.gripper>=.9:
        monitor.observe('opened',step,supported=True,source='public_gripper_state')
        if release_hand is not None and np.linalg.norm(np.asarray(hand.tcp_pos)-release_hand.tcp_pos)>=.06:
            monitor.observe('withdrawn',step,supported=True,source='public_tcp_and_opening')
    measured=state.measurements
    source,destination=(measured.get(k,{}) for k in ('source','destination'))
    fresh=state.measured_step==step
    if fresh and source.get('status')=='ok' and destination.get('status')=='ok':
        if getattr(state, 'entry_observed', False):
            monitor.observe('aligned',step,supported=True,source='current_relative_geometry')
        if state.result_status=='relation_confirmed':
            monitor.observe('stable_support',step,supported=True,source='multi_frame_relative_geometry')
            memory.setdefault('support_anchor',np.asarray(destination['xyz_m']))
            memory.setdefault('object_anchor',np.asarray(source['xyz_m']))
        if 'support_anchor' in memory:
            drift=np.linalg.norm(np.asarray(destination['xyz_m'])-memory['support_anchor'])
            sigma=float(destination.get('sigma_m',.004))
            stationary=drift+2*sigma<=.010
            # The order requires carried evidence before support_static.
            memory['support_static']=(step,bool(stationary))
    if observed and observed.get('status')=='confirmed':
        regrasp_threshold=state.description.get('terminal_regrasp_lift_m')
        threshold=regrasp_threshold or state.description.get('minimum_lift_m')
        sufficient=not threshold
        if threshold and fresh and source.get('status')=='ok' and 'object_anchor' in memory:
            sufficient=(source['xyz_m'][2]-memory['object_anchor'][2]
                        -2*source.get('sigma_m',.004)>=threshold)
        object_observation=memory.get('object_observation')
        if threshold and object_observation and object_observation[0]==step:
            motion=object_observation[1].get('motion',{})
            if motion.get('status')=='measured':
                # Track physical material; never use the TCP displacement as object lift.
                center=np.asarray(motion['current_center'])
                origin = (memory.get('regrasp_object_origin') if regrasp_threshold
                          else motion.get('original_center'))
                if origin is not None:
                    sufficient=center[2]-origin[2]-2*motion['sigma_m']>=threshold
        monitor.observe('carried',step,supported=sufficient,source='instance_motion_verifier')
    support=memory.get('support_observation')
    if support and support[0]==step:
        if support[1]['status']=='static':
            memory['support_static']=(step,True)
        elif support[1]['status']=='moving' and observed and observed.get('status')=='confirmed':
            monitor.observe('support_static',step,supported=False,
                            source='current_support_geometry',contradiction=True)
    static=memory.get('support_static')
    if static and static[0]==step:
        monitor.observe('support_static',step,supported=static[1],source='current_support_geometry')
    if observed and (observed.get('status') in ('stationary','wrong','co_moving')
                     or observed.get('support_co_motion') is True):
        monitor.observe('carried',step,supported=False,source='instance_motion_verifier',contradiction=True)
    return monitor.receipt()


def advance_features(belief,state,step,hand):
    """Propagate frame conditions without minting new visual observations."""
    from .hosts import robodojo_kinematics as kin
    memory=belief.instances.setdefault(state.reference,{})
    for name,entry in memory.get('tracks',{}).items():
        track=entry['track']
        track.predict(step)
        if name=='source' and entry['frame'][0]=='hand' and state.holder is None:
            rotation=kin.rot_from_quat(hand.eef_quat)
            track.xyz=rotation@track.xyz+np.asarray(hand.tcp_pos)
            track.covariance=rotation@track.covariance@rotation.T
            entry['frame']=('world',None)
            # Release changes the motion model, not the last observation date.
            track.covariance+=np.eye(3)*.004**2
        if state.stability=='slipping' and name=='source':
            track.covariance+=np.eye(3)*.01**2
    memory['last_event_step']=step
