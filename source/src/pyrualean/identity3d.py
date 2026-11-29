"""Offline opt-in identity evidence from 3D-trained matches and calibrated RGB.

No robot action, task name, object truth, learned metric depth or table plane.
Triangulation uses synchronized views only; time-separated views test motion.
"""
import numpy as np
from scipy.spatial import cKDTree
from .mast3r_geometry import triangulate
from .mast3r_auto_v36 import inside, consistent_source_points
from .openvl_geometry import calibrated_view


POLICY = dict(min_points=6, min_views=2, pixel_error=4., separation_px=8.,
              min_fraction=.7, max_static_fraction=.2, max_sigma_m=.015,
              min_span_px=10., source_join_px=2.)


def motion_votes(xyz, observed_rc, metadata, transform, policy=POLICY):
    """Compare mutually exclusive static and gripper-rigid hypotheses."""
    view = calibrated_view(metadata)
    moving = xyz @ transform[:3, :3].T + transform[:3, 3]
    r0, c0, z0 = view.project(xyz)
    r1, c1, z1 = view.project(moving)
    static, carry = np.c_[r0, c0], np.c_[r1, c1]
    e0 = np.linalg.norm(static - observed_rc, axis=1)
    e1 = np.linalg.norm(carry - observed_rc, axis=1)
    separate = np.linalg.norm(static - carry, axis=1) >= policy['separation_px']
    valid = separate & (z0 > .02) & (z1 > .02)
    return valid & (e1 <= policy['pixel_error']) & (e0 > policy['pixel_error']), valid & (e0 <= policy['pixel_error']) & (e1 > policy['pixel_error'])


def verdict(views, holding, policy=POLICY):
    supported = [v for v in views if v['carry'] >= policy['min_points']
                 and v['carry'] / max(v['matched'], 1) >= policy['min_fraction']
                 and v['carry_span_px'] >= policy['min_span_px']]
    contradiction = any(v['static'] >= policy['min_points'] and
                        v['static'] / max(v['matched'], 1) > policy['max_static_fraction'] for v in views)
    if holding and len(supported) >= policy['min_views'] and not contradiction:
        return 'confirmed'
    return 'unknown'


def infer(packet, matcher, policy=POLICY):
    source, before, after = (packet[k] for k in ('source', 'before', 'after'))
    camera = packet['camera']; ref = source[camera]
    mask = packet['mask']; points, pixels, sigmas = [], [], []
    calls, timing = 0, 0.

    def match(a, b):
        nonlocal calls, timing
        result = matcher.match(a['rgb'], b['rgb'])
        calls += 1; timing += result['match_wall_s']
        return result

    stereo = []
    for name, frame in source.items():
        if name == camera:
            continue
        m = match(ref, frame)
        fit = triangulate(ref['meta'], frame['meta'], m['rc_a'], m['rc_b'])
        keep = inside(mask, m['rc_a']) & fit['accepted'] & (fit['sigma_m'] <= policy['max_sigma_m'])
        # The already selected RGB-derived centre only excludes unrelated scene geometry.
        keep &= np.linalg.norm(fit['xyz_m'] - packet['anchor'], axis=1) <= .12
        points.extend(fit['xyz_m'][keep]); pixels.extend(m['rc_a'][keep]); sigmas.extend(fit['sigma_m'][keep])
        stereo.append(dict(camera=name, total_matches=len(keep), calibrated_target_points=int(keep.sum())))
    out = dict(status='unknown', stereo=stereo, views=[], points=0, policy=policy,
               metric_geometry='synchronized calibrated triangulation', learned_metric_points_used=False)
    if not points:
        return {**out, 'reason':'no_selected_3d_points', 'model_calls':calls, 'matching_wall_s':timing}
    xyz, rc, sigma = np.asarray(points), np.asarray(pixels), np.asarray(sigmas)
    ids, _ = consistent_source_points(xyz, rc, sigma)
    xyz, rc = xyz[ids], rc[ids]
    out['points'] = len(xyz)
    if len(xyz) < policy['min_points']:
        return {**out, 'reason':'insufficient_selected_3d_points', 'model_calls':calls, 'matching_wall_s':timing}
    # Validate that the old selected surface is still at its source pose at closure.
    before_ok = np.zeros(len(xyz), bool)
    for name, frame in before.items():
        m = match(ref, frame)
        if not len(m['rc_a']): continue
        dist, idx = cKDTree(m['rc_a']).query(rc)
        v = calibrated_view(frame['meta']); r, c, z = v.project(xyz)
        before_ok |= (dist <= policy['source_join_px']) & (z > .02) & (np.linalg.norm(np.c_[r,c]-m['rc_b'][idx],axis=1)<=policy['pixel_error'])
    out['preclose_supported_points'] = int(before_ok.sum())
    xyz, rc = xyz[before_ok], rc[before_ok]
    if len(xyz) < policy['min_points']:
        return {**out, 'reason':'source_to_preclose_disconnected', 'model_calls':calls, 'matching_wall_s':timing}
    for name, frame in after.items():
        m = match(ref, frame)
        if not len(m['rc_a']): continue
        dist, idx = cKDTree(m['rc_a']).query(rc)
        valid = dist <= policy['source_join_px']
        chosen = np.flatnonzero(valid)
        # Do not count multiple source points joined to the same matched pixel.
        _, unique = np.unique(idx[chosen], return_index=True); chosen = chosen[unique]
        carry, static = motion_votes(xyz[chosen], m['rc_b'][idx[chosen]], frame['meta'], packet['motion'], policy)
        span = float(np.linalg.norm(np.ptp(rc[chosen][carry],axis=0))) if carry.any() else 0.
        out['views'].append(dict(camera=name, matched=len(chosen), carry=int(carry.sum()),
                                 static=int(static.sum()), carry_span_px=span))
    out.update(status=verdict(out['views'],packet['holding'],policy),
               reason='calibrated_motion_test',model_calls=calls,matching_wall_s=timing)
    return out
