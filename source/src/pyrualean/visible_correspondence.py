"""Category-independent visible material matching; semantics are search hints.

DINOv2 proposes correspondence regions. Mask support, local RGB texture and
calibrated geometry establish usable points; reverse matches detect conflicts. No table
height, cube dimensions or inferred hidden surface enters this estimator.
"""
from collections import OrderedDict
from hashlib import sha256
from itertools import combinations

import cv2
import numpy as np

from .dinov2_features import PATCH
from .phase_geometry import triangulate_point


def unknown(reason, **details):
    return dict(status='unknown', reason=reason, xyz_m=None, **details)


def contains(mask, points):
    points = np.asarray(points, float).reshape(-1, 2)
    finite = np.isfinite(points).all(axis=1)
    rc = np.rint(np.where(np.isfinite(points), points, -1)).astype(int)
    valid = finite & (rc >= 0).all(axis=1) & (rc < np.array(mask.shape)).all(axis=1)
    result = np.zeros(len(rc), bool)
    result[valid] = np.asarray(mask, bool)[tuple(rc[valid].T)]
    return result


def epipolar_distance(source, target, seed, pixels):
    ray = np.asarray(source.rays(*seed), float)
    # Project a line, not a task-dependent depth/height interval. Cheirality is
    # checked by triangulation, so this works for any calibrated camera pair.
    points = source.pos + np.array([.1, 10.])[:, None] * ray
    r, c, _ = target.project(points)
    a, b = np.c_[r, c]
    direction = b-a
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length < 1e-8:
        return np.full(len(pixels), np.inf)
    delta = np.asarray(pixels)-a
    return np.abs(delta[:, 0]*direction[1]-delta[:, 1]*direction[0])/length


def warp_points(matrix, rc):
    homogeneous = np.c_[np.asarray(rc).reshape(-1, 2), np.ones(np.asarray(rc).reshape(-1, 2).shape[0])]
    projected = homogeneous @ matrix.T
    return projected[:, :2] / projected[:, 2:]


def token_spacing(rc):
    if len(rc) < 2:
        return float(PATCH)
    distance = np.linalg.norm(rc[:, None]-rc[None, :], axis=-1)
    np.fill_diagonal(distance, np.inf)
    return float(np.median(distance.min(axis=1)))


def fit_similarity(source, target, tolerance):
    """A collinear token group supports a similarity, not a full surface warp."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if len(source) < 3:
        return None, None
    affine, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
        ransacReprojThreshold=tolerance, maxIters=1000, confidence=.99)
    matrix = np.vstack([affine, [0, 0, 1]]) if affine is not None else None
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
        return None, None
    return matrix, inliers.ravel().astype(bool)


def fit_surface_warp(views, source, target, tolerance):
    """Fit a local plane-induced warp with known cameras (three parameters).

    An unconstrained eight-parameter homography can explain mutually wrong
    token matches. Here every hypothesis also obeys the calibrated baseline.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if len(source) < 3:
        return None, None
    if np.linalg.matrix_rank(source-source.mean(axis=0)) < 2:
        return fit_similarity(source, target, tolerance)
    a, b = views
    rays = a.rot @ np.array([[0, 1/a.fx, -a.cx/a.fx], [-1/a.fy, 0, a.cy/a.fy], [0, 0, -1]])
    projection = np.array([[0, -b.fy, -b.cy], [b.fx, 0, -b.cx], [0, 0, -1]]) @ b.rot.T
    base, epipole = projection @ rays, projection @ (a.pos-b.pos)
    x = np.c_[source, np.ones(len(source))]
    rotated = x @ base.T
    lhs = (target*epipole[2]-epipole[:2])[:, :, None]*x[:, None]
    rhs = rotated[:, :2]-target*rotated[:, 2:]

    def solve(indices):
        w = np.linalg.lstsq(lhs[indices].reshape(-1, 3), rhs[indices].reshape(-1), rcond=None)[0]
        return base+epipole[:, None]*w[None, :], w

    if len(source) <= 12:
        samples = list(combinations(range(len(source)), 3))
    else:
        rng = np.random.default_rng(0)
        samples = [rng.choice(len(source), 3, replace=False) for _ in range(128)]
    best, selected = None, None
    for sample in samples:
        ids = list(sample)
        if np.linalg.matrix_rank(lhs[ids].reshape(-1, 3)) < 3:
            continue
        matrix, w = solve(ids)
        errors = np.linalg.norm(warp_points(matrix, source)-target, axis=1)
        keep = (errors <= tolerance) & (x @ w > 0) & ((x @ matrix.T)[:, 2] > 0)
        score = (int(keep.sum()), -float(np.median(errors[keep])) if keep.any() else -np.inf)
        if best is None or score > best:
            best, selected = score, keep
    if selected is None or selected.sum() < 3:
        return None, None
    matrix, w = solve(selected)
    return matrix, selected


def sample_pixels(image, rc):
    points = np.asarray(rc, np.float32)
    return cv2.remap(image, points[..., 1], points[..., 0], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def refine_patch(views, images, masks, seed, matrix, search_radius):
    """Compare the same physical footprint after scale and perspective warping.

    The local mapping is estimated from several DINO correspondences. Samples
    outside either instance are excluded; background cannot supply the texture.
    """
    seed = np.asarray(seed, float)
    predicted = warp_points(matrix, [seed])[0]
    jacobian = (warp_points(matrix, seed + np.eye(2))-predicted).T
    scales = np.linalg.svd(jacobian, compute_uv=False)
    if not np.isfinite(scales).all() or min(scales) < .02 or max(scales) > 50:
        return unknown('degenerate_local_warp')
    # Sample at the poorer of the two image resolutions, with antialiasing.
    stride = max(1., 1/min(scales))
    offsets = np.stack(np.mgrid[-4:5, -4:5], axis=-1).reshape(-1, 2) * stride
    source_rc = seed + offsets
    target_offsets = warp_points(matrix, source_rc)-predicted
    source_valid = contains(masks[0], source_rc)
    if source_valid.sum() < 40:
        return unknown('insufficient_visible_patch')
    source_image, target_image = [np.asarray(im, np.float32)/255 for im in images]
    for which, sampling in enumerate((stride, stride*max(scales))):
        if sampling > 1.2:
            smoothed = cv2.GaussianBlur((source_image, target_image)[which], (0, 0), .5*(sampling-1))
            if which == 0:
                source_image = smoothed
            else:
                target_image = smoothed
    query = sample_pixels(source_image, source_rc[None])[0]
    if np.std(query[source_valid], axis=0).mean() < .025:
        return unknown('untextured_source_patch')
    radius = max(2, min(32, int(np.ceil(search_radius))))
    rr, cc = np.mgrid[-radius:radius+1, -radius:radius+1]
    candidates = np.rint(predicted).astype(int)+np.c_[rr.ravel(), cc.ravel()]
    good = contains(masks[1], candidates) & (epipolar_distance(*views, seed, candidates) <= 2.)
    candidates = candidates[good]
    if not len(candidates):
        return unknown('no_visible_pixel_candidates')
    samples = candidates[:, None]+target_offsets
    valid = contains(masks[1], samples.reshape(-1, 2)).reshape(len(candidates), -1) & source_valid
    weights = valid[..., None].astype(float)
    count = weights.sum(axis=1, keepdims=True).clip(1)
    values = sample_pixels(target_image, samples)
    a = (query[None]-(query[None]*weights).sum(axis=1, keepdims=True)/count)*weights
    b = (values-(values*weights).sum(axis=1, keepdims=True)/count)*weights
    score = np.sum(a*b, axis=(1, 2)) / np.maximum(
        np.linalg.norm(a.reshape(len(a), -1), axis=1)*np.linalg.norm(b.reshape(len(b), -1), axis=1), 1e-9)
    score[valid.sum(axis=1) < 40] = -1
    winner = int(score.argmax())
    details = dict(source_rc=seed.tolist(), target_rc=candidates[winner].tolist(),
                   texture_similarity=float(score[winner]), patch_scale_range=scales.tolist())
    if score[winner] < .65:
        return unknown('ambiguous_or_changed_texture', **details)
    return dict(status='matched', **details)


class VisibleMatcher:
    def __init__(self, features):
        self.features = features
        self.pairs = OrderedDict()

    def prepare_pair(self, views, images, masks):
        digest = sha256()
        for view, image, mask in zip(views, images, masks):
            digest.update(np.ascontiguousarray(image).tobytes())
            digest.update(np.ascontiguousarray(mask).tobytes())
            digest.update(np.asarray(view.pose).tobytes())
            digest.update(np.asarray([view.fx, view.fy, view.cx, view.cy]).tobytes())
        key = digest.hexdigest()
        if key not in self.pairs:
            self.pairs[key] = self._prepare_pair(views, images, masks)
        self.pairs.move_to_end(key)
        while len(self.pairs) > 6:
            self.pairs.popitem(last=False)
        return self.pairs[key]

    def _prepare_pair(self, views, images, masks):
        region = getattr(self.features, 'region_features', None)
        a_rc, a_features = region(images[0], masks[0]) if region else self.features.frame_features(images[0])
        b_rc, b_features = region(images[1], masks[1]) if region else self.features.frame_features(images[1])
        valid_a, valid_b = contains(masks[0], a_rc), contains(masks[1], b_rc)
        spacing_a, spacing_b = token_spacing(a_rc), token_spacing(b_rc)
        a_rc, b_rc = a_rc[valid_a], b_rc[valid_b]
        if min(len(a_rc), len(b_rc)) < 3:
            return unknown('no_masked_epipolar_tokens')
        if hasattr(a_features, 'device'):
            import torch
            ia = torch.as_tensor(np.flatnonzero(valid_a), device=a_features.device)
            ib = torch.as_tensor(np.flatnonzero(valid_b), device=b_features.device)
            scores = (a_features[ia] @ b_features[ib].T).float().detach().cpu().numpy()
        else:
            scores = a_features[valid_a] @ b_features[valid_b].T
        allowed = np.array([epipolar_distance(*views, seed, b_rc) <= max(2., spacing_b)
                            for seed in a_rc])
        scores = np.where(allowed & np.isfinite(scores), scores, -1)
        nearest, reverse = scores.argmax(axis=1), scores.argmax(axis=0)
        mutual = (reverse[nearest] == np.arange(len(a_rc))) & (scores.max(axis=1) >= .35)
        source, target = a_rc[mutual], b_rc[nearest[mutual]]
        matrix, support = fit_surface_warp(views, source, target, max(2., spacing_b))
        if matrix is None:
            return unknown('insufficient_correspondence_group', coarse_pairs=len(source))
        # Refinement is shared by every query for this pair. Spatially spread
        # points prevent one distinctive texture patch from defining the fit.
        candidates = source[support]
        chosen = []
        for _ in range(min(24, len(candidates))):
            distance = (np.linalg.norm(candidates-candidates.mean(axis=0), axis=1) if not chosen else
                        np.min([np.linalg.norm(candidates-p, axis=1) for p in chosen], axis=0))
            chosen.append(candidates[int(distance.argmax())])
        refined = [refine_patch(views, images, masks, seed, matrix, spacing_b) for seed in chosen]
        good = [f for f in refined if f['status'] == 'matched']
        matrix, support = fit_surface_warp(views, [f['source_rc'] for f in good], [f['target_rc'] for f in good], 2.)
        if matrix is None:
            reason = ('untextured_source_patch' if refined and all(
                r.get('reason') == 'untextured_source_patch' for r in refined) else 'insufficient_refined_group')
            return unknown(reason, coarse_pairs=len(source), refined_pairs=len(good))
        good = [f for f, keep in zip(good, support) if keep]
        if len(good) < 3:
            return unknown('insufficient_refined_group')
        return dict(status='ok', matrix=matrix, support=good, spacing_a=spacing_a, spacing_b=spacing_b,
                    coarse_pairs=len(source))

    def propose(self, views, images, masks, seed):
        pair = self.prepare_pair(views, images, masks)
        if pair['status'] != 'ok':
            return pair
        # The fitted mapping is local evidence, not permission to extrapolate
        # over another side of a curved or multi-face object.
        support = np.asarray([p['source_rc'] for p in pair['support']], np.float32)
        hull = cv2.convexHull(support[:, ::-1].copy())
        if cv2.pointPolygonTest(hull, tuple(np.asarray(seed, float)[::-1]), True) < -pair['spacing_a']:
            return unknown('outside_matched_surface')
        result = refine_patch(views, images, masks, seed, pair['matrix'], min(3., pair['spacing_b']))
        result['group_support'] = len(pair['support'])
        if result['status'] == 'matched':
            # Use the jointly fitted surface for subpixel geometry. A single
            # noisy RGB peak validates appearance but must not undo that fit.
            projected = warp_points(pair['matrix'], [seed])[0]
            result['photometric_target_rc'] = result['target_rc']
            result['group_residual_px'] = float(np.linalg.norm(projected-result['target_rc']))
            result['target_rc'] = projected.tolist()
        return result

    def support_seeds(self, views, images, masks):
        interiors = [cv2.erode(np.asarray(m, np.uint8), np.ones((3, 3), np.uint8)).astype(bool) for m in masks]
        pair = self.prepare_pair(views, images, interiors)
        return [p['source_rc'] for p in pair.get('support', [])]

    def associate_reference(self, reference, view, image, masks):
        """Recover a static instance using the same calibrated correspondence test.

        A coarse projected silhouette need not overlap its newly visible side.
        Competing distinct masks remain ambiguous; no category or size is used.
        """
        if reference is None or np.allclose(reference['view'].pose, view.pose, atol=1e-5):
            return None, []
        views, images = [reference['view'], view], [reference['rgb'], image]
        candidates, diagnostics = [], []
        for index, mask in enumerate(masks):
            pair_masks = [reference['mask'], mask]
            seeds = self.support_seeds(views, images, pair_masks)
            fits = []
            for seed in seeds[:3]:
                fits.append(self.match(views, images, pair_masks, seed))
                if fits[-1]['status'] == 'ok':
                    break
            fit = next((f for f in fits if f['status'] == 'ok'), None)
            pair = self.prepare_pair(views, images, [cv2.erode(np.asarray(m, np.uint8),
                np.ones((3, 3), np.uint8)).astype(bool) for m in pair_masks])
            diagnostics.append(dict(candidate=index, support=len(seeds), accepted=fit is not None,
                reason=None if fit is not None else pair.get('reason', 'geometry_rejected'),
                checks=[{k: f[k] for k in ('status', 'reason', 'diagnostics', 'roundtrip_px') if k in f} for f in fits]))
            if fit is not None:
                candidates.append((len(seeds), index))
        if not candidates:
            return None, diagnostics
        best = max(candidates)[1]
        from .sam3_grasp import iou
        if any(iou(masks[best], masks[index]) < .85 for _, index in candidates):
            return None, diagnostics
        return best, diagnostics

    def match(self, views, images, masks, seed):
        if len(views) != 2 or len(images) != 2 or len(masks) != 2:
            raise ValueError('One synchronized RGB pair and two associated instance masks are required')
        if any(np.shape(m) != tuple(v.shape) or im.shape != (*v.shape, 3)
               for v, im, m in zip(views, images, masks)):
            raise ValueError('RGB, masks and calibration must have matching image sizes')
        if not contains(masks[0], [seed])[0]:
            return unknown('source_not_visible_material')
        # Patch comparison masks out background after warping; only its center
        # must lie inside the material, including narrow objects.
        interiors = [cv2.erode(np.asarray(m, np.uint8), np.ones((3, 3), np.uint8)).astype(bool) for m in masks]
        if not contains(interiors[0], [seed])[0]:
            return unknown('source_patch_crosses_boundary')
        forward = self.propose(views, images, interiors, seed)
        if forward['status'] != 'matched':
            return forward
        pair = self.prepare_pair(views, images, interiors)
        reverse = refine_patch(views[::-1], images[::-1], interiors[::-1], forward['target_rc'],
                               np.linalg.inv(pair['matrix']), min(3., pair['spacing_a']))
        cycle = (float(np.linalg.norm(np.subtract(reverse['target_rc'], seed)))
                 if reverse['status'] == 'matched' else None)
        diagnostics = {k: v for k, v in forward.items() if k != 'status'}
        diagnostics.update(roundtrip_px=cycle, reverse_reason=reverse.get('reason'))
        if cycle is not None and cycle > 4.:
            return unknown('roundtrip_conflict', **diagnostics)
        fit = triangulate_point(views, [seed, forward['target_rc']],
                                pixel_sigma_px=max(2., forward.get('group_residual_px', 0)),
                                min_ray_angle_deg=5., max_reprojection_px=4., max_std_m=.020)
        return {**fit, **diagnostics, 'method': 'dinov2_visible_correspondence',
                'geometry_kind': 'point', 'observability': 'visible',
                'semantic_status': 'proposal', 'actionable': fit['status'] == 'ok',
                'correspondence_check': 'bidirectional' if cycle is not None else 'forward_only',
                'sigma_m': max(fit.get('std_xyz_m', [.008]))}


def local_plane(points):
    """A measured local patch normal; not a hidden contact face or aperture."""
    if len(points) < 4:
        return unknown('insufficient_local_points')
    xyz = np.asarray([p['xyz_m'] for p in points])
    center = xyz.mean(axis=0)
    _, singular, axes = np.linalg.svd(xyz-center, full_matrices=False)
    residual = float(np.max(np.abs((xyz-center) @ axes[-1])))
    if singular[1] < .006 or residual > .003:
        return unknown('local_patch_not_planar', residual_m=residual)
    return dict(status='ok', geometry_kind='plane', xyz_m=center.tolist(), normal=axes[-1].tolist(),
                residual_m=residual, extent_m=(2*np.max(np.abs((xyz-center) @ axes[:2].T), axis=0)).tolist(),
                observability='visible', actionable=False, method='matched_local_plane',
                sigma_m=max(p.get('sigma_m', .008) for p in points))


def measure_visible_feature(matcher, spec, proposals, frames, *, center_prior=None):
    """Measure visible material independently of the feature's semantic proposal.

    Empty aperture centers are fitted from observed boundary curves, not matched
    as material. A visible anchor does not stand in for an invisible face.
    """
    kind = spec.get('kind', 'point')
    result = dict(status='unknown', reason='no_verified_visible_correspondence', kind=kind,
                  geometry_kind=kind, actionable=False, constraints=[], matching_diagnostics=[],
                  visible_views=len(frames))
    proposals = {p['camera']: p for p in proposals}
    successes, primary = [], None
    # A few spatially separated seeds also work when the requested part is
    # hidden; these become explicitly different visible anchors.
    pairs = [(a, b) for i, a in enumerate(frames) for b in list(frames)[i+1:]
             if (not frames[a].get('reference_camera') and not frames[b].get('reference_camera')
                 or frames[a].get('reference_camera') == b or frames[b].get('reference_camera') == a)]
    pairs.sort(key=lambda pair: max(frames[name].get('reference_rank', 0) for name in pair))
    result['pair_count'] = len(pairs)
    if not pairs:
        result['reason'] = 'insufficient_associated_views'
    for a, b in pairs:
        # Older keyframes are a bounded recovery path, not extra work after
        # current/latest views already established visible geometry.
        if successes and max(frames[name].get('reference_rank', 0) for name in (a,b)) > 0:
            continue
        def preference(name):
            mask = np.asarray(frames[name]['mask'], bool)
            proposed = proposals.get(name, {}).get('center_rc')
            return (int(proposed is not None and contains(mask, [proposed])[0]), int(mask.sum()))
        if preference(b) > preference(a):
            a, b = b, a
        first, second = frames[a], frames[b]
        mask = np.asarray(first['mask'], bool)
        inner = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        pixels = np.argwhere(inner)
        if not len(pixels):
            continue
        proposed = proposals.get(a, {}).get('center_rc')
        exact = proposed is not None and contains(inner, [proposed])[0] and kind != 'opening'
        seeds = [np.asarray(proposed)] if exact else []
        # Farthest-point coverage inside the associated material mask, capped at
        # five queries per pair. No category, dimensions or table plane is used.
        for _ in range(5-len(seeds)):
            if not seeds:
                dist = cv2.distanceTransform(inner.astype(np.uint8), cv2.DIST_L2, 5)
                seed = np.asarray(np.unravel_index(dist.argmax(), dist.shape))
            else:
                distances = np.min([np.linalg.norm(pixels-s, axis=1) for s in seeds], axis=0)
                if distances.max() < 6:
                    break
                seed = pixels[distances.argmax()]
            seeds.append(seed)
        # Reuse the group's observed points, including when the requested
        # semantic feature is hidden. They remain separately named geometry.
        if hasattr(matcher, 'support_seeds'):
            support = matcher.support_seeds([first['view'], second['view']], [first['rgb'], second['rgb']],
                                            [mask, second['mask']])
            for candidate in support:
                if len(seeds) >= getattr(matcher, 'max_queries', 12):
                    break
                if min((np.linalg.norm(np.subtract(candidate, s)) for s in seeds), default=np.inf) >= 4:
                    seeds.append(np.asarray(candidate))
        for n, seed in enumerate(seeds):
            fit = matcher.match([first['view'], second['view']], [first['rgb'], second['rgb']],
                                [mask, second['mask']], seed)
            result['matching_diagnostics'].append(dict(cameras=[a, b], seed_rc=seed.tolist(),
                status=fit['status'], reason=fit.get('reason'), diagnostics=fit.get('diagnostics'),
                roundtrip_px=fit.get('roundtrip_px')))
            if fit['status'] != 'ok':
                continue
            fit.update(cameras=[a, b], semantic_status='proposal' if exact and n == 0 else 'visible_anchor')
            successes.append(fit)
            if exact and n == 0 and primary is None:
                primary = fit
        if primary is not None and kind == 'axis':
            end = proposals.get(a, {}).get('end_rc')
            if end is not None:
                endpoint = matcher.match([first['view'], second['view']], [first['rgb'], second['rgb']],
                                         [mask, second['mask']], end)
                if endpoint['status'] == 'ok':
                    vector = np.subtract(endpoint['xyz_m'], primary['xyz_m'])
                    length = np.linalg.norm(vector)
                    if length > 3*np.hypot(primary['sigma_m'], endpoint['sigma_m']):
                        result.update(axis=(vector/length).tolist(), geometry_kind='axis')
    # Each anchor is observation-local. Reusing a semantic name does not prove
    # that two independently proposed pixels are the same physical point.
    result['constraints'] = [{**p, 'constraint_id': f"visible_anchor:{i}"} for i, p in enumerate(successes)]
    if primary is not None:
        result.update(status='ok', reason=None, xyz_m=primary['xyz_m'], sigma_m=primary['sigma_m'],
                      covariance_m2=primary['covariance_m2'], geometry_kind=result.get('geometry_kind', 'point'),
                      method=primary['method'], observability='visible', semantic_status='proposal', actionable=True)
        if kind != 'axis' or 'axis' not in result:
            result['geometry_kind'] = 'point'
    plane = local_plane(successes)
    if plane['status'] == 'ok':
        result['constraints'].append(plane)
    if successes:
        # A visible patch's representative point is useful for aiming the next
        # view. It is neither the object's center nor a hidden contact feature.
        result['visible_surface'] = dict(status='ok', geometry_kind='visible_surface',
            xyz_m=np.median([p['xyz_m'] for p in successes], axis=0).tolist(),
            points_xyz_m=[p['xyz_m'] for p in successes], sigma_m=max(p['sigma_m'] for p in successes),
            method=successes[0]['method'], observability='visible', actionable=False,
            usable_for_view=True, usable_for_contact=False, usable_for_success=False)
    # Boundary fitting uses a coarse prior only for initialization; all residuals
    # and degeneracy checks come from calibrated, observed rim curves.
    rims = [p for p in proposals.values() if p.get('rim_rc') is not None]
    if kind == 'opening' and len(rims) >= 2 and center_prior is not None:
        from .contact_features import fit_opening
        scales = []
        for p in rims:
            r, c, depth = p['view'].project(np.asarray(center_prior))
            if depth > 0:
                scales.append(np.median(np.linalg.norm(np.asarray(p['rim_rc'])-[r,c], axis=1))*depth/p['view'].fx)
        radius = float(np.median(scales)) if scales else 0.
        if not np.isfinite(radius) or radius <= 0:
            return result
        fit = fit_opening([p['view'] for p in rims], [p['rim_rc'] for p in rims], center_prior,
                          radius_range=(max(.0001, radius/4), max(.001, radius*4)))
        result['boundary_fit'] = fit
        if fit['status'] == 'ok':
            result.update(status='ok', reason=None, geometry_kind='opening', xyz_m=fit['center_xyz_m'],
                          axis=fit['axis'], radius_m=min(fit['radii_m']), sigma_m=.008,
                          method='calibrated_visible_boundary', observability='visible',
                          actionable=True, uncertainty_model='engineering_floor_not_calibrated')
    return result
