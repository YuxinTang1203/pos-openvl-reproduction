"""Calibrated silhouette intersection for released objects with unknown support height."""

import numpy as np


def measure_contact_patch(samples, seed, *, normal=(0., 0., 1.), radius=.025):
    """Bidirectional calibrated patch stereo of a selected material point.

    Migrated from the successful local feature stereo replay. The search is
    confined to the selected instance, and reverse matching must recover the
    original pixel. No support height, silhouette center or object label enters
    the geometry. A patch yields a point, not a surface normal or full pose.
    """
    import cv2
    from itertools import combinations
    from .phase_geometry import triangulate_point

    seed = np.asarray(seed, dtype=float)
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    prepared = [(v, np.asarray(mask, bool), cv2.cvtColor(np.asarray(rgb)[..., :3], cv2.COLOR_RGB2GRAY))
                for v, mask, rgb in samples]

    def search(first, second, pixel):
        src, mask, gray = first
        dst, other, image = second
        ray = src.rays(*pixel)
        depth = (seed-src.pos) @ ray / (ray @ ray)
        distance = np.linalg.norm(src.pos + depth*ray-seed)
        if distance >= radius:
            return None
        half = np.sqrt((radius**2-distance**2)/(ray @ ray))
        low, high = depth-half, depth+half
        rr, cc, dz = dst.project(src.pos + np.array([[low], [high]])*ray)
        if low <= 0 or min(dz) <= 0:
            return None
        n = max(2, int(np.ceil(np.hypot(rr[1]-rr[0], cc[1]-cc[0])*2))+1)
        t = np.linspace(0, 1, n)
        depths = ((1-t)*low/dz[0]+t*high/dz[1])/((1-t)/dz[0]+t/dz[1])
        rows, cols = np.mgrid[-3:4, -3:4] + np.asarray(pixel)[:, None, None]

        def patch(im, valid, r, c):
            if min(r.min(), c.min()) < 0 or r.max() >= im.shape[0]-1 or c.max() >= im.shape[1]-1:
                return None
            coords = c.astype(np.float32), r.astype(np.float32)
            if cv2.remap(valid.astype(np.uint8), *coords, cv2.INTER_NEAREST).mean() < .9:
                return None
            values = cv2.remap(im, *coords, cv2.INTER_LINEAR).astype(float)
            if values.std() < 2:
                return None
            values -= values.mean()
            return values / np.linalg.norm(values)

        template = patch(gray, mask, rows, cols)
        if template is None:
            return None
        rays = src.rays(rows, cols)
        candidates = []
        for z in depths:
            # Warp the patch on the supplied contact tangent plane, rather than
            # assuming it faces the source camera. Its depth remains unknown.
            denominator = rays @ normal
            if np.min(np.abs(denominator)) < 1e-6:
                continue
            scales = z * (ray @ normal) / denominator
            r, c, dep = dst.project(src.pos+rays*scales[..., None])
            values = patch(image, other, r, c) if dep.min() > 0 else None
            if values is not None:
                candidates.append((float(np.sum(template*values)), np.array([r[3, 3], c[3, 3]])))
        if not candidates:
            return None
        score, match = max(candidates, key=lambda item: item[0])
        rival = max((s for s, p in candidates if np.linalg.norm(p-match) >= 3), default=-1.)
        return match if score >= .70 and score-rival >= .03 else None

    estimates = []
    for first, second in combinations(prepared, 2):
        row, col, depth = first[0].project(seed)
        if depth <= 0:
            continue
        reference = np.array([row, col])
        # A grasp point can lie on a repeated stripe. Measure distinctive nearby
        # texture on the same tangent patch, then transfer its depth to that ray.
        valid = cv2.erode(first[1].astype(np.uint8), np.ones((7, 7), np.uint8))
        rr, cc = np.indices(valid.shape)
        valid[np.hypot(rr-row, cc-col) > first[0].fx * .012 / depth] = 0
        corners = cv2.goodFeaturesToTrack(first[2], 8, .05, 3, mask=valid)
        sources = [reference, *(point[0][::-1] for point in corners)] if corners is not None else [reference]
        for source in sources:
            match = search(first, second, source)
            reverse = search(second, first, match) if match is not None else None
            if reverse is None or np.linalg.norm(reverse-source) > 2:
                continue
            fit = triangulate_point([first[0], second[0]], [source, match],
                                    min_ray_angle_deg=5., max_reprojection_px=1.5, max_std_m=.006)
            if fit['status'] == 'ok':
                ray = first[0].rays(*reference)
                if abs(ray @ normal) < 1e-6:
                    continue
                point = first[0].pos + ray * ((np.asarray(fit['xyz_m'])-first[0].pos) @ normal / (ray @ normal))
                estimates.append({**fit, 'xyz_m': point.tolist()})
    if not estimates:
        return {'status': 'unknown', 'reason': 'contact_correspondence_not_observed'}
    points = np.array([fit['xyz_m'] for fit in estimates])
    sigma = np.max([fit['std_xyz_m'] for fit in estimates], axis=0)
    if np.any(np.ptp(points, axis=0) > 3*sigma):
        return {'status': 'unknown', 'reason': 'contact_matches_disagree', 'points': len(points)}
    return {'status': 'measured', 'xyz_m': np.median(points, axis=0).tolist(), 'normal': None,
            'std_xyz_m': sigma.tolist(), 'points': len(estimates),
            'method': 'bidirectional_contact_stereo', 'center_updated': False}


def measure_silhouettes(observations, anchor, radius, *, spacing=.002, diagnostics=None):
    """Return the bounds of the visible hull, or abstain if they are unconstrained."""
    def reject(reason, **details):
        if diagnostics is not None:
            diagnostics.update(reason=reason, **details)
        return None

    origin = np.asarray(anchor, dtype=float)
    directions = np.array([view.pos - origin for view, _, _ in observations])
    if len(directions) < 2:
        return reject("insufficient_views", views=len(directions))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # Height needs horizontal parallax around the object.
    if np.max(np.linalg.norm(directions[:, None, :2] - directions[None, :, :2], axis=2)) < .30:
        return reject("insufficient_height_parallax")
    axis = np.arange(-radius, radius + spacing / 2, spacing)
    points = np.stack(np.meshgrid(*(origin[:, None] + axis), indexing="ij"), axis=-1).reshape(-1, 3)
    support = np.zeros(len(points), dtype=np.uint8)
    inside = np.ones(len(points), dtype=bool)
    for view, mask, occluded in observations:
        row, col, depth = view.project(points)
        row, col = np.rint(row).astype(int), np.rint(col).astype(int)
        height, width = view.shape
        in_image = (depth > .02) & (0 <= row) & (row < height) & (0 <= col) & (col < width)
        indices = np.flatnonzero(in_image)
        pixels = (row[indices], col[indices])
        visible = ~occluded[pixels]
        foreground = mask[pixels]
        inside[indices] &= ~visible | foreground
        support[indices] += visible & foreground
    hull = points[inside & (support >= 2)]
    if len(hull) < 24:
        return reject("insufficient_consistent_hull", hull_points=len(hull))
    if np.any(np.max(np.abs(hull - origin), axis=0) >= radius - 1.5 * spacing):
        return reject("hull_touches_search_boundary", hull_points=len(hull))
    low, high = np.quantile(hull, [.01, .99], axis=0)
    if np.any(high - low <= 2 * spacing):
        return reject("degenerate_hull_extent")
    if diagnostics is not None:
        diagnostics.update(reason="bounded_visual_hull", hull_points=len(hull))
    return {"center_xyz_m": ((low + high) / 2).tolist(),
            "silhouette_z_span_m": [float(low[2]), float(high[2])]}


def measure_textured_plane(samples):
    """Metric height of a mutually matched, approximately horizontal visible patch.

    RGB, calibrated views and instance masks only. No object category or support plane.
    A textureless/tilted/inconsistent patch abstains; it is not a solid-object center.
    """
    import cv2
    from itertools import combinations
    from .phase_geometry import triangulate_point
    features = []
    for view, mask, rgb in samples:
        gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
        keys, descriptors = cv2.SIFT_create().detectAndCompute(gray, mask.astype(np.uint8) * 255)
        features.append((view, keys, descriptors))
    points = []
    for (v, keys, a), (w, other, b) in combinations(features, 2):
        if a is None or b is None or min(len(a), len(b)) < 2:
            continue
        matcher = cv2.BFMatcher()
        reverse = {m[0].queryIdx: m[0].trainIdx for m in matcher.knnMatch(b, a, k=2)
                   if len(m) == 2 and m[0].distance < .7 * m[1].distance}
        for pair in matcher.knnMatch(a, b, k=2):
            if len(pair) != 2 or pair[0].distance >= .7 * pair[1].distance:
                continue
            m = pair[0]
            if reverse.get(m.trainIdx) != m.queryIdx:
                continue
            fit = triangulate_point([v, w], [keys[m.queryIdx].pt[::-1], other[m.trainIdx].pt[::-1]],
                                    min_ray_angle_deg=5., max_reprojection_px=1.5, max_std_m=.006)
            if fit['status'] == 'ok':
                points.append(fit['xyz_m'])
    points = np.unique(np.round(points, 5), axis=0) if points else []
    if len(points) < 3:
        return {'status': 'unknown', 'reason': 'insufficient_texture_correspondences', 'points': len(points)}
    points = np.asarray(points)
    # Require a coherent patch, not a selected convenient point or a silhouette extremum.
    if np.ptp(points[:, 2]) > .004 or np.linalg.norm(np.ptp(points[:, :2], axis=0)) < .010:
        return {'status': 'unknown', 'reason': 'nonhorizontal_or_inconsistent_patch', 'points': len(points)}
    return {'status': 'measured', 'surface_z_m': float(np.median(points[:, 2])),
            'points': len(points), 'z_span_m': float(np.ptp(points[:, 2]))}


def measure_plane_sweep(samples, expected_z, radius=.04):
    """Calibrated plane-sweep stereo using normalized patch correlation.

    Measures a horizontal textured surface; requires agreement in both image directions.
    """
    import cv2
    from itertools import combinations
    heights = np.arange(expected_z - radius, expected_z + radius + .0005, .001)
    estimates = []
    for first, second in combinations(samples, 2):
        pair = []
        for (v, mask, rgb), (w, other_mask, other_rgb) in ((first, second), (second, first)):
            clean = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            rr, cc = np.nonzero(clean)
            if len(rr) < 40:
                break
            indices = np.linspace(0, len(rr)-1, min(1500, len(rr))).astype(int)
            rr, cc = rr[indices], cc[indices]
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            other_gray = cv2.cvtColor(other_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            original = gray[rr, cc]
            scores = []
            for z in heights:
                xy, valid = v.on_plane(rr, cc, z)
                points = np.column_stack((xy, np.full(len(xy), z)))
                r, c, depth = w.project(points)
                coords = (c.astype(np.float32).reshape(1,-1), r.astype(np.float32).reshape(1,-1))
                visible = cv2.remap(other_mask.astype(np.uint8), *coords, cv2.INTER_NEAREST).ravel() > 0
                visible &= valid & (depth > .02)
                if visible.sum() < max(40, .6*len(rr)):
                    scores.append(-1.); continue
                warped = cv2.remap(other_gray, *coords, cv2.INTER_LINEAR).ravel()
                a, b = original[visible], warped[visible]
                a, b = a-a.mean(), b-b.mean()
                scores.append(float(a@b / max(1e-6,np.linalg.norm(a)*np.linalg.norm(b))))
            best = int(np.argmax(scores)); peak = scores[best]
            good = heights[np.asarray(scores) >= peak-.03]
            if best in (0,len(heights)-1) or peak < .8 or np.ptp(good) > .008:
                break
            pair.append(float(heights[best]))
        if len(pair)==2 and abs(pair[0]-pair[1]) <= .003:
            estimates.append(float(np.mean(pair)))
    if not estimates or np.ptp(estimates) > .004:
        return {'status':'unknown','reason':'plane_sweep_not_constrained','pair_estimates_m':estimates}
    return {'status':'measured','surface_z_m':float(np.median(estimates)),
            'method':'bidirectional_plane_sweep','pair_estimates_m':estimates}
