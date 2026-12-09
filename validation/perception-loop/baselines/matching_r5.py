"""Category-independent visible material matching; semantics are search hints.

DINOv2 proposes correspondence regions. Mask support, local RGB texture and
calibrated geometry establish usable points; reverse matches detect conflicts. No table
height, cube dimensions or inferred hidden surface enters this estimator.
"""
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


def patches(rgb, points, radius=4):
    offsets = np.stack(np.mgrid[-radius:radius+1, -radius:radius+1], axis=-1).reshape(-1, 2)
    samples = np.asarray(points)[:, None, :] + offsets
    values = cv2.remap(rgb.astype(np.float32)/255, samples[..., 1].astype(np.float32),
                       samples[..., 0].astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT101).reshape(len(points), -1, 3)
    values -= values.mean(axis=1, keepdims=True)
    values = values.reshape(len(points), -1)
    norm = np.linalg.norm(values, axis=1)
    return values/np.maximum(norm[:, None], 1e-9), norm/np.sqrt(values.shape[1])


class VisibleMatcher:
    def __init__(self, features):
        self.features = features

    def propose(self, views, images, masks, seed):
        src, dst = views
        region = getattr(self.features, 'region_features', None)
        a_rc, a_features = region(images[0], masks[0]) if region else self.features.frame_features(images[0])
        b_rc, b_features = region(images[1], masks[1]) if region else self.features.frame_features(images[1])
        allowed = contains(masks[1], b_rc) & (epipolar_distance(src, dst, seed, b_rc) <= PATCH)
        if not allowed.any():
            return unknown('no_masked_epipolar_tokens')
        index = int(np.linalg.norm(a_rc-seed, axis=1).argmin())
        # Keep the high dimensional dot product on the encoder's device.
        if hasattr(b_features, 'device'):
            import torch
            inds = torch.as_tensor(np.flatnonzero(allowed), device=b_features.device)
            scores = (b_features[inds] @ a_features[index]).float().detach().cpu().numpy()
        else:
            scores = b_features[allowed] @ a_features[index]
        if not np.isfinite(scores).all() or scores.max() < .35:
            return unknown('weak_dinov2_similarity')
        order = np.argsort(scores)[::-1][:4]
        tokens = np.rint(b_rc[allowed][order]).astype(int)
        # Pixel refinement retains plausible token hypotheses and records the
        # texture-peak margin as a diagnostic rather than a second veto.
        yy, xx = np.mgrid[-PATCH:PATCH+1, -PATCH:PATCH+1]
        candidates = np.unique((tokens[:, None, :]+np.c_[yy.ravel(), xx.ravel()]).reshape(-1, 2), axis=0)
        good = contains(masks[1], candidates) & (epipolar_distance(src, dst, seed, candidates) <= 2.)
        h, w = images[1].shape[:2]
        good &= (candidates >= 4).all(axis=1) & (candidates < [h-4, w-4]).all(axis=1)
        candidates = candidates[good]
        if not len(candidates):
            return unknown('no_visible_pixel_candidates')
        query, texture = patches(images[0], [seed])
        if texture[0] < .025:
            return unknown('untextured_source_patch')
        values, strength = patches(images[1], candidates)
        similarity = values @ query[0]
        similarity[strength < .025] = -1
        winner = int(similarity.argmax())
        point, score = candidates[winner], float(similarity[winner])
        competitors = np.linalg.norm(candidates-point, axis=1) > 4.
        margin = score - float(similarity[competitors].max()) if competitors.any() else 1.
        details = dict(source_rc=np.asarray(seed).tolist(), target_rc=point.tolist(),
                       dino_similarity=float(scores.max()), texture_similarity=score, texture_margin=margin)
        if score < .65:
            return unknown('ambiguous_or_changed_texture', **details)
        return dict(status='matched', **details)

    def match(self, views, images, masks, seed):
        if len(views) != 2 or len(images) != 2 or len(masks) != 2:
            raise ValueError('One synchronized RGB pair and two associated instance masks are required')
        if any(np.shape(m) != tuple(v.shape) or im.shape != (*v.shape, 3)
               for v, im, m in zip(views, images, masks)):
            raise ValueError('RGB, masks and calibration must have matching image sizes')
        if not contains(masks[0], [seed])[0]:
            return unknown('source_not_visible_material')
        # A patch crossing the mask boundary can be background, not the object.
        interiors = [cv2.erode(np.asarray(m, np.uint8), np.ones((5, 5), np.uint8)).astype(bool) for m in masks]
        if not contains(interiors[0], [seed])[0]:
            return unknown('source_patch_crosses_boundary')
        forward = self.propose(views, images, interiors, seed)
        if forward['status'] != 'matched':
            return forward
        reverse = self.propose(views[::-1], images[::-1], interiors[::-1], forward['target_rc'])
        cycle = (float(np.linalg.norm(np.subtract(reverse['target_rc'], seed)))
                 if reverse['status'] == 'matched' else None)
        diagnostics = {k: v for k, v in forward.items() if k != 'status'}
        diagnostics.update(roundtrip_px=cycle, reverse_reason=reverse.get('reason'))
        if cycle is not None and cycle > 4.:
            return unknown('roundtrip_conflict', **diagnostics)
        fit = triangulate_point(views, [seed, forward['target_rc']], pixel_sigma_px=2.,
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
                  geometry_kind=kind, actionable=False, constraints=[], matching_diagnostics=[])
    proposals = {p['camera']: p for p in proposals}
    successes, primary = [], None
    # A few spatially separated seeds also work when the requested part is
    # hidden; these become explicitly different visible anchors.
    pairs = [(a, b) for i, a in enumerate(frames) for b in list(frames)[i+1:]]
    for a, b in pairs:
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
