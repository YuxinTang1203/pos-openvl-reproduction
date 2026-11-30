"""RGB-only local surfaces and robust matched SE(3), never silhouette solids."""
from itertools import combinations
import cv2
import numpy as np
from .phase_geometry import triangulate_point


def reconstruct(samples, *, matcher=None, min_world_z=None):
    features = []
    diagnostics = {'view_keypoints': [], 'pairs': [], 'accepted_points': 0}
    for view, mask, rgb in samples:
        gray = cv2.cvtColor(np.asarray(rgb)[..., :3], cv2.COLOR_RGB2GRAY)
        keys, descriptors = cv2.SIFT_create(nfeatures=400).detectAndCompute(
            gray, cv2.erode(np.asarray(mask, np.uint8), np.ones((3, 3), np.uint8))*255)
        features.append((view, keys, descriptors))
        diagnostics['view_keypoints'].append(len(keys))
    points, descriptors, deviations, anchors = [], [], [], []
    indexes = {id(sample[0]): i for i,sample in enumerate(samples)}
    def remember(first,second,pixel,other):
        values = np.full((len(samples),2),np.nan)
        values[indexes[id(first)]] = pixel
        values[indexes[id(second)]] = other
        anchors.append(values)
    for (v, keys, a), (w, other, b) in combinations(features, 2):
        if a is None or b is None or min(len(a), len(b)) < 2:
            continue
        pair_diagnostic = {'mutual_matches': 0, 'accepted': 0, 'rejections': {}}
        diagnostics['pairs'].append(pair_diagnostic)
        bf = cv2.BFMatcher()
        reverse = {p[0].queryIdx:p[0].trainIdx for p in bf.knnMatch(b,a,k=2)
                   if len(p)==2 and p[0].distance < .7*p[1].distance}
        for pair in bf.knnMatch(a,b,k=2):
            if len(pair)!=2 or pair[0].distance >= .7*pair[1].distance:
                continue
            m = pair[0]
            if reverse.get(m.trainIdx)!=m.queryIdx:
                continue
            pair_diagnostic['mutual_matches'] += 1
            fit = triangulate_point([v,w],[keys[m.queryIdx].pt[::-1],other[m.trainIdx].pt[::-1]],
                                    min_ray_angle_deg=5., max_reprojection_px=1.5, max_std_m=.006)
            if fit['status']=='ok':
                points.append(fit['xyz_m'])
                descriptors.append(a[m.queryIdx])
                deviations.append(max(fit['std_xyz_m']))
                remember(v,w,keys[m.queryIdx].pt[::-1],other[m.trainIdx].pt[::-1])
                pair_diagnostic['accepted'] += 1
            else:
                reason = fit.get('reason', 'unknown')
                pair_diagnostic['rejections'][reason] = pair_diagnostic['rejections'].get(reason, 0) + 1
    if len(points) < 12:
        from .patch_stereo import correspond
        diagnostics['patch_pairs'] = []
        for first, second in combinations(samples, 2):
            matches, diagnostic = correspond(first, second)
            diagnostics['patch_pairs'].append(diagnostic)
            gray = cv2.cvtColor(np.asarray(first[2])[..., :3], cv2.COLOR_RGB2GRAY)
            for match in matches:
                row, col = match['source_rc']
                _, descriptor = cv2.SIFT_create().compute(gray, [cv2.KeyPoint(float(col), float(row), 9.)])
                if descriptor is not None:
                    points.append(match['xyz_m'])
                    descriptors.append(descriptor[0])
                    deviations.append(max(match['std_xyz_m']))
                    remember(first[0],second[0],match['source_rc'],match['target_rc'])
    enough = len(points) >= 6
    if enough:
        unique = np.unique(np.round(np.asarray(points)/.002).astype(int),axis=0)
        enough = len(unique)>=6 and np.linalg.svd(unique-unique.mean(0),compute_uv=False)[1] >= 2.5
    if matcher is not None and not enough:
        from .mast3r_auto_v36 import inside
        diagnostics['learned_pairs'] = []
        for first, second in combinations(samples, 2):
            v, source_mask, source_rgb = first
            w, target_mask, target_rgb = second
            report = {'accepted': 0}
            diagnostics['learned_pairs'].append(report)
            if any(np.asarray(mask).mean() > .8 for mask in (source_mask,target_mask)):
                report['reason'] = 'explicit_instance_masks_required'
                continue
            if getattr(matcher,'calls',0) >= getattr(matcher,'max_calls',32):
                report['reason'] = 'matcher_budget_exhausted'
                continue
            try:
                match = matcher.match(source_rgb,target_rgb)
                a,b = np.asarray(match['rc_a']),np.asarray(match['rc_b'])
                if a.ndim != 2 or a.shape[1] != 2 or a.shape != b.shape:
                    raise ValueError('Expected paired original-image pixels')
            except (OSError,RuntimeError,ValueError,ImportError,KeyError,cv2.error) as exc:
                report['reason'] = 'matcher_failed:' + type(exc).__name__
                continue
            source = inside(source_mask,a)
            target = inside(target_mask,b)
            shared = source & target
            report.update(source_matches=int(source.sum()),target_matches=int(target.sum()),
                          shared_matches=int(shared.sum()))
            # Each selected instance must explain the matches in both directions.
            if (shared.sum() < 1 or shared.sum()/max(1,source.sum()) < .6
                    or shared.sum()/max(1,target.sum()) < .6):
                report['reason'] = 'cross_instance_ambiguity'
                continue
            support_points = []
            for pixel, other in zip(a[shared],b[shared]):
                fit = triangulate_point([v,w],[pixel,other],min_ray_angle_deg=5.,
                                        max_reprojection_px=1.5,max_std_m=.006)
                if fit['status'] == 'ok':
                    support_points.append(fit['xyz_m'])
            normal = None
            if len(support_points) >= 6:
                cloud = np.asarray(support_points)
                center = np.median(cloud,axis=0)
                _,_,axes = np.linalg.svd(cloud-center,full_matrices=False)
                candidate = axes[-1]
                planar = np.quantile(np.abs((cloud-center)@candidate),.9) <= .004
                if planar and np.dot(v.pos-center,candidate)*np.dot(w.pos-center,candidate) < 0:
                    report['reason'] = 'opposite_sides_of_opaque_patch'
                    continue
                if planar:
                    normal = candidate
            gray = cv2.cvtColor(np.asarray(source_rgb)[..., :3],cv2.COLOR_RGB2GRAY)
            for pixel, other in zip(a[shared],b[shared]):
                fit = triangulate_point([v,w],[pixel,other],min_ray_angle_deg=5.,
                                        max_reprojection_px=1.5,max_std_m=.006)
                if fit['status'] != 'ok':
                    continue
                from .patch_stereo import corroborate
                verified, score = corroborate(first,second,pixel,other,fit['xyz_m'],normal)
                if not verified:
                    report['uncorroborated_material_matches'] = report.get('uncorroborated_material_matches',0)+1
                    continue
                _, descriptor = cv2.SIFT_create().compute(
                    gray,[cv2.KeyPoint(float(pixel[1]),float(pixel[0]),9.)])
                if descriptor is None:
                    continue
                points.append(fit['xyz_m'])
                descriptors.append(descriptor[0])
                deviations.append(max(fit['std_xyz_m']))
                remember(v,w,pixel,other)
                report['accepted'] += 1
    if min_world_z is not None and points:
        if not np.isfinite(min_world_z):
            raise ValueError('finite public support-plane bound required')
        keep = np.asarray(points)[:,2] >= min_world_z
        diagnostics['below_public_support_plane'] = int((~keep).sum())
        points = list(np.asarray(points)[keep])
        descriptors = list(np.asarray(descriptors)[keep])
        deviations = list(np.asarray(deviations)[keep])
        anchors = list(np.asarray(anchors)[keep])
    diagnostics['accepted_points'] = len(points)
    if not points:
        return {'status':'unknown','reason':'insufficient_surface_matches','diagnostics':diagnostics,
                'capabilities': {'landmarks': False, 'surface_normal': False, 'rigid_motion_estimation': False, 'object_pose': False}}
    points = np.asarray(points)
    _, ids = np.unique(np.round(points/.002).astype(int),axis=0,return_index=True)
    points = points[ids]
    if len(points)<6 or np.linalg.svd(points-points.mean(0),compute_uv=False)[1]<.005:
        return {'status':'partial','reason':'insufficient_rigid_surface_support','diagnostics':diagnostics,
                'points':points,'descriptors':np.asarray(descriptors)[ids],
                'anchors_rc':np.asarray(anchors)[ids].transpose(1,0,2),
                'sigma_m':max(.002,float(np.max(np.asarray(deviations)[ids]))),
                'capabilities': {'landmarks': True, 'surface_normal': False, 'rigid_motion_estimation': False, 'object_pose': False},
                'source':'calibrated_sparse_correspondences',
                'conditions':['selected_visible_material','calibrated_views','static_during_capture']}
    _, _, vt = np.linalg.svd(points-points.mean(0), full_matrices=False)
    normal = vt[-1]
    residual = np.abs((points-points.mean(0)) @ normal)
    return {'status':'measured','diagnostics':diagnostics,'points':points,'descriptors':np.asarray(descriptors)[ids],
            'anchors_rc':np.asarray(anchors)[ids].transpose(1,0,2),
            'normal':normal if np.quantile(residual,.9)<.004 else None,'sigma_m':max(.002,float(np.max(np.asarray(deviations)[ids]))),
            'planar':bool(np.quantile(residual,.9)<.004),
            'conditions':['selected_visible_material','calibrated_views','static_during_capture'],
            'capabilities': {'landmarks': True, 'surface_normal': bool(np.quantile(residual,.9)<.004), 'rigid_motion_estimation': True, 'object_pose': False},
            'uncertainty_scope':'Pixel/ray conditioning only; excludes matching and calibration bias.',
            'source':'calibrated_visible_material_correspondences'}


def rigid_fit(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<3:
        raise ValueError('paired 3D points required')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('finite 3D points required')
    if min(np.linalg.svd(x-x.mean(0),compute_uv=False)[1] for x in (a,b))<1e-5:
        raise ValueError('collinear surface')
    u,_,vt=np.linalg.svd((a-a.mean(0)).T @ (b-b.mean(0)))
    r=vt.T @ u.T
    if np.linalg.det(r)<0:
        vt[-1]*=-1
        r=vt.T @ u.T
    t=b.mean(0)-r@a.mean(0)
    return r,t


def register(reference,current):
    if reference.get('status')!='measured' or current.get('status')!='measured':
        return {'status':'unknown','reason':'surface_missing'}
    a,b=reference['descriptors'],current['descriptors']
    matcher=cv2.BFMatcher()
    reverse={p[0].queryIdx:p[0].trainIdx for p in matcher.knnMatch(b,a,k=2)
             if len(p)==2 and p[0].distance<.7*p[1].distance}
    pairs=[p[0] for p in matcher.knnMatch(a,b,k=2)
           if len(p)==2 and p[0].distance<.7*p[1].distance and reverse.get(p[0].trainIdx)==p[0].queryIdx]
    if len(pairs)<6:
        return {'status':'unknown','reason':'temporal_correspondence_missing'}
    a=np.array([reference['points'][p.queryIdx] for p in pairs])
    b=np.array([current['points'][p.trainIdx] for p in pairs])
    threshold=max(.004, 2*np.hypot(reference['sigma_m'],current['sigma_m']))
    # Do not accept arbitrarily uncertain measurements by widening the gate.
    if threshold>.018:
        return {'status':'unknown','reason':'surface_uncertainty_too_large'}
    rng=np.random.default_rng(0);best=None
    for _ in range(80):
        ids=rng.choice(len(a),3,replace=False)
        try:r,t=rigid_fit(a[ids],b[ids])
        except ValueError:continue
        residual=np.linalg.norm(a@r.T+t-b,axis=1);keep=residual<threshold
        if best is None or keep.sum()>best.sum():best=keep
    if best is None or best.sum()<6 or best.mean()<.7:
        return {'status':'unknown','reason':'inconsistent_rigid_surface'}
    r,t=rigid_fit(a[best],b[best])
    angle=float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))
    translation_residual=np.linalg.norm((b[best]-a[best])-np.median(b[best]-a[best],axis=0),axis=1)
    return {'status':'measured','rotation':r,'translation':t,'angle_deg':angle,
            'motion':'translation' if angle<2 and np.max(translation_residual)<.004 else 'rigid',
            'sigma_m':threshold/2,'inliers':int(best.sum()),'source':'matched_visible_surface_se3'}
