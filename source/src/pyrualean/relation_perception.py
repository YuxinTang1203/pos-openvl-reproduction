"""Read-only support relations from calibrated instance silhouettes.

No support plane, cached height, task name, or action controller is accepted.
All views in one measurement must depict the same instant and same instances.
Visual hulls constrain geometry, not physical contact forces or object identity.
"""
import numpy as np
import cv2
from itertools import combinations
from scipy.spatial import ConvexHull


def convex_contact_gap(first, second):
    """Signed separating-axis gap for convex geometry, in metres.

    Axis-aligned bounding boxes overstate penetration for tilted objects. Use
    face normals and edge cross products of the actual posed shapes instead.
    Positive means separated; negative means interpenetrating shape proxies.
    """
    a,b=np.asarray(first,float),np.asarray(second,float)
    ha,hb=ConvexHull(a),ConvexHull(b)
    def edges(points,hull):
        pairs={tuple(sorted((int(i),int(j)))) for face in hull.simplices for i,j in combinations(face,2)}
        d=np.array([points[j]-points[i] for i,j in pairs]);d/=np.linalg.norm(d,axis=1)[:,None]
        return d
    ea,eb=edges(a,ha),edges(b,hb)
    axes=np.vstack((ha.equations[:,:3],hb.equations[:,:3],np.cross(ea[:,None],eb[None]).reshape(-1,3)))
    norm=np.linalg.norm(axes,axis=1);axes=axes[norm>1e-8]/norm[norm>1e-8,None]
    pa,pb=a@axes.T,b@axes.T
    gaps=np.maximum(pa.min(axis=0)-pb.max(axis=0),pb.min(axis=0)-pa.max(axis=0))
    return float(gaps.max())


def _seed(observations):
    origins, rays = [], []
    for view, mask, _ in observations:
        r, c = np.nonzero(mask)
        if len(r) < 16:
            continue
        ray = view.rays(np.median(r), np.median(c))
        origins.append(view.pos)
        rays.append(ray / np.linalg.norm(ray))
    if len(rays) < 2:
        return None
    projection = np.eye(3)[None] - np.einsum('ni,nj->nij', rays, rays)
    matrix = projection.sum(axis=0)
    if np.linalg.cond(matrix) > 100:
        return None
    # Mask centres only centre a broad search volume; they are not homologous
    # surface points and are never returned as a measured object position.
    return np.linalg.solve(matrix, np.einsum('nij,nj->i', projection, origins))


def free_geometry(observations, *, radius_m=.12, spacing_m=.002, pixel_margin=1):
    """Bound the visible hull in free 3D; abstain for incomplete constraints.

    observations: (calibrated view, selected mask, occlusion mask) tuples.
    Returns outer bounds with pixel-margin and grid uncertainty. Unknown carries
    no usable location. A single view never borrows an old absolute height.
    """
    if radius_m <= 0 or spacing_m <= 0 or pixel_margin < 0:
        raise ValueError('Positive search/grid sizes and nonnegative pixel margin required')
    unknown = lambda reason: {'status': 'unknown', 'reason': reason, 'bounds_m': None}
    if len(observations) < 2:
        return unknown('insufficient_current_views')
    if len(observations) > 2:
        fits = [free_geometry(list(pair), radius_m=radius_m, spacing_m=spacing_m,
                              pixel_margin=pixel_margin) for pair in combinations(observations, 2)]
        good = [f for f in fits if f['status'] == 'measured']
        if not good:
            return unknown('no_consistent_view_pair')
        # Competing spatial hypotheses remain ambiguous; never choose by height.
        centres = np.array([f['center_xyz_m'] for f in good])
        if np.max(np.linalg.norm(centres[:,None]-centres[None,:],axis=-1)) > .02:
            return unknown('conflicting_view_pairs')
        return max(good, key=lambda f: min(f['mask_coverage']))
    origin = _seed(observations)
    if origin is None:
        return unknown('insufficient_parallax_or_masks')
    axis = np.arange(-radius_m, radius_m + spacing_m / 2, spacing_m)
    grid = np.stack(np.meshgrid(*(origin[:, None] + axis), indexing='ij'), axis=-1).reshape(-1, 3)
    valid = np.ones(len(grid), dtype=bool)
    votes = np.zeros(len(grid), dtype=np.uint8)
    margins = []
    for view, mask, occluded in observations:
        mask, occluded = np.asarray(mask, bool), np.asarray(occluded, bool)
        if mask.shape != tuple(view.shape) or occluded.shape != mask.shape:
            raise ValueError('Masks must match the original calibrated image')
        kernel = np.ones((2 * pixel_margin + 1,) * 2, np.uint8)
        expanded = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
        r, c, depth = view.project(grid)
        r, c = np.rint(r).astype(int), np.rint(c).astype(int)
        inside = (depth > .02) & (r >= 0) & (c >= 0) & (r < mask.shape[0]) & (c < mask.shape[1])
        ids = np.flatnonzero(inside)
        foreground = expanded[r[ids], c[ids]]
        hidden = occluded[r[ids], c[ids]]
        valid[ids] &= foreground | hidden
        votes[ids] += foreground & ~hidden
        margins.append(pixel_margin * np.linalg.norm(origin-view.pos) / min(view.fx, view.fy))
    points = grid[valid & (votes >= 2)]
    if len(points) < 24:
        return unknown('inconsistent_or_occluded_silhouettes')
    if np.any(np.max(np.abs(points-origin), axis=0) > radius_m-2*spacing_m):
        return unknown('unbounded_hull')
    low, high = points.min(axis=0), points.max(axis=0)
    if np.any(high-low < 2*spacing_m):
        return unknown('degenerate_hull')
    error = spacing_m + max(margins)
    coverage = []
    for view, mask, occluded in observations:
        r,c,_ = view.project(points)
        r,c = np.rint(r).astype(int),np.rint(c).astype(int)
        inside = (r>=0)&(r<mask.shape[0])&(c>=0)&(c<mask.shape[1])
        projected = np.zeros(mask.shape,np.uint8)
        projected[r[inside],c[inside]] = 1
        projected = cv2.dilate(projected,np.ones((3,3),np.uint8)).astype(bool)
        visible = mask & ~occluded
        coverage.append(float((projected & visible).sum()/max(1,visible.sum())))
    if min(coverage) < .5:
        return unknown('silhouettes_do_not_explain_same_object')
    return {'status': 'measured', 'bounds_m': [low.tolist(), high.tolist()],
            'center_xyz_m': ((low+high)/2).tolist(), 'boundary_error_m': float(error),
            'mask_coverage': coverage,
            'views': len(observations), 'method': 'calibrated_free_space_silhouette_intersection',
            'limitations': ['Conditional on selected instance masks and simultaneous calibration.',
                           'Occluded surfaces and segmentation bias are not certified contact geometry.']}


def support_relation(target, reference, *, contact_tolerance_m=.006):
    """Instantaneous geometry only; contact-compatible is not supported success."""
    if contact_tolerance_m <= 0:
        raise ValueError('contact_tolerance_m must be positive')
    if any(g.get('status') != 'measured' for g in (target, reference)):
        return {'status': 'unknown', 'reason': 'unmeasured_current_geometry'}
    a, b = np.asarray(target['bounds_m']), np.asarray(reference['bounds_m'])
    error = target['boundary_error_m'] + reference['boundary_error_m']
    overlap = np.minimum(a[1, :2], b[1, :2])-np.maximum(a[0, :2], b[0, :2])
    gap = a[0, 2]-b[1, 2]
    method='axis_aligned_bounds'
    bearing=True
    if 'vertices_xyz_m' in target and 'vertices_xyz_m' in reference:
        va,vb=np.asarray(target['vertices_xyz_m']),np.asarray(reference['vertices_xyz_m'])
        gap=convex_contact_gap(va,vb);method='convex_separating_axes'
        footprint=ConvexHull(vb[:,:2]);centre=va.mean(axis=0)
        bearing=(centre[2]>vb.mean(axis=0)[2] and
                 np.all(footprint.equations[:,:2]@centre[:2]+footprint.equations[:,2]<=0))
    if np.any(overlap + error < 0):
        status = 'separated'
    elif bearing and np.all(overlap - error > 0) and gap-error > contact_tolerance_m:
        status = 'above_with_gap'
    elif bearing and np.all(overlap-error > 0) and abs(gap)+error <= contact_tolerance_m:
        status = 'contact_compatible'
    else:
        status = 'unknown'
    return {'status': status, 'xy_overlap_m': overlap.tolist(),
            'contact_gap_interval_m': [float(gap-error), float(gap+error)],
            'geometry_method':method, 'gravity_bearing':bool(bearing),
            'reason': 'current_relative_geometry', 'physical_support_confirmed': False}


def support_transition(before, after, *, released, withdrawn, same_instances,
                       elapsed_s, stability_tolerance_m=.004):
    """Temporal evidence is required for support or loss of a prior relation.

    A falling/slipping cause is not inferred from a single separated image.
    Missing identity, release, withdrawal or time evidence cannot prove success.
    """
    result = {'status': 'unknown', 'success': False}
    if not same_instances or elapsed_s <= 0:
        return {**result, 'reason': 'missing_identity_or_chronology'}
    prior, current = before['relation']['status'], after['relation']['status']
    if prior == 'contact_compatible' and current in ('separated', 'above_with_gap'):
        return {**result, 'status': 'support_relation_lost',
                'reason': 'previous_contact_relation_no_longer_holds; cause_unresolved'}
    if current == 'above_with_gap':
        return {**result, 'status': 'suspended', 'reason': 'resolved_gap_above_reference'}
    if current == 'separated':
        return {**result, 'status': 'separated', 'reason': 'resolved_lateral_separation'}
    if prior != 'contact_compatible' or current != prior or not released or not withdrawn:
        return {**result, 'reason': 'support_requires_contact_release_withdrawal_and_persistence'}
    if any(frame[k].get('uncertainty_calibrated') is False
           for frame in (before, after) for k in ('target', 'reference')):
        return {**result, 'reason': 'pose_uncertainty_not_calibrated'}
    drift = max(np.linalg.norm(np.subtract(before[k]['center_xyz_m'], after[k]['center_xyz_m']))
                for k in ('target', 'reference'))
    if drift > stability_tolerance_m:
        return {**result, 'reason': 'object_or_reference_moved', 'drift_m': float(drift)}
    return {'status': 'supported', 'success': True, 'drift_m': float(drift),
            'scope': 'Observed persistent support relation, conditional on identity and geometry.'}


def fixed_camera_stability(current,previous,mask, metres_per_pixel):
 a=cv2.cvtColor(current,cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(previous,cv2.COLOR_RGB2GRAY)
 seed=cv2.goodFeaturesToTrack(a,40,.01,2,mask=cv2.dilate(mask.astype('uint8'),np.ones((3,3),'uint8')))
 if seed is None:return {'stable':False,'reason':'no_trackable_features'}
 # This checks small stationary residuals, not large-motion tracking. A coarse
 # pyramid would include moving arms far outside these small object regions.
 rr,cc=np.nonzero(mask);width=max(5,min(21,int(min(np.ptp(rr)+1,np.ptp(cc)+1)//2)|1))
 flow=dict(winSize=(width,width),maxLevel=0)
 p,ok,_=cv2.calcOpticalFlowPyrLK(a,b,seed,None,**flow)
 q,back,_=cv2.calcOpticalFlowPyrLK(b,a,p,None,**flow)
 good=(ok.ravel()>0)&(back.ravel()>0)&(np.linalg.norm((q-seed).reshape(-1,2),axis=1)<1)
 count=int(good.sum());motion=float(np.median(np.linalg.norm((p-seed).reshape(-1,2)[good],axis=1))) if count else None
 return {'stable':count>=3 and metres_per_pixel is not None and motion*metres_per_pixel<.004,'motion_bound_m': None if motion is None or metres_per_pixel is None else motion*metres_per_pixel,'window_px':width,'points':count,'median_motion_px':motion,'scope':'fixed-camera RGB persistence, not 3D contact'}
