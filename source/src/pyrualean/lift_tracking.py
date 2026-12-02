"""Follow selected RGB points through the lift and compare two rigid-motion hypotheses."""
import os
import time
import cv2
import numpy as np

from . import sam3_grasp
from .hosts import robodojo_kinematics as kin, robodojo_tools as tools


def bound_seed_mask(primitives, target, observation, camera, view, robot, masks):
    """Transfer an intact source-camera identity to a close-up, using its 3D anchor.

    A flattened top silhouette can leave the wrist image even while the target
    centre remains visible. Do not reselect by text in that close-up. Require
    the original camera to still identify the bound instance, then segment the
    projected anchor. This proposes tracking seeds, never grasp success.
    """
    if camera == target.camera:
        return None, {'reason': 'no_independent_source_view'}
    source_view, source_masks, source_robot = sam3_grasp.observe(primitives, observation, target.camera, target.query)
    if source_view is None or source_robot is None:
        return None, {'reason': 'source_identity_unavailable'}
    expected = sam3_grasp.expected_region(source_view, target.surface, source_robot)
    index, status, overlap = sam3_grasp.associate(expected, sam3_grasp.clean_masks(source_masks, source_robot))
    log = {'source_camera': target.camera, 'source_overlap': overlap, 'source_status': status}
    if index is None or overlap < .40:
        return None, {**log, 'reason': 'source_identity_unavailable'}
    row, col, depth = view.project(target.center)
    if depth <= .02 or not (0 <= row < view.shape[0] and 0 <= col < view.shape[1]):
        return None, {**log, 'reason': 'bound_anchor_out_of_view'}
    row, col = int(row), int(col)
    if robot[row, col]:
        return None, {**log, 'reason': 'bound_anchor_occluded'}
    containing = [m for m in masks if m[row, col]]
    if containing:
        # Suppress contained part proposals using the same interior used for LK
        # seeds (boundary pixels are already excluded). Distinct overlapping
        # instances cannot be collapsed this way.
        whole = max(containing, key=np.count_nonzero)
        interiors = [cv2.erode(m.astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool) for m in containing]
        if all(not np.any(interior & ~whole) for interior in interiors):
            return whole, {**log, 'reason': 'bound_source_point_transfer', 'anchor_rc': [row, col],
                           'segment_source': 'whole_instance_candidate', 'candidate_count': len(containing)}
        return None, {**log, 'reason': 'ambiguous_anchor_candidates'}
    rgb = tools._camera(observation, camera)['color']
    result = primitives.sam3_client.segment(rgb, point=[row, col], min_score=.2)
    mask = None if result.mask is None else np.asarray(result.mask, dtype=bool)
    if (not result.found or mask is None or mask.shape != view.shape or not mask[row, col]
            or not 20 <= mask.sum() <= .45 * mask.size):
        return None, {**log, 'reason': 'no_bound_point_segment'}
    mask = sam3_grasp.clean_masks([mask], robot)[0]
    if not mask[row, col] or mask.sum() < 20:
        return None, {**log, 'reason': 'bound_point_segment_occluded'}
    return mask, {**log, 'reason': 'bound_source_point_transfer', 'anchor_rc': [row, col],
                  'segment_source': 'point_prompt'}


def appearance_motion(primitives, target, observations, camera, source_mask, surface, poses):
    """Require the original appearance at the moving pose across two lift heights."""
    source = sam3_grasp.mask_chroma(observations[0], camera, source_mask)
    if source is None:
        return {"status": "unknown", "checkpoints": []}
    initial = poses[0]
    distances = [kin.tcp(pose)[2] - kin.tcp(initial)[2] for pose in poses]
    mid = next((i for i, distance in enumerate(distances) if .020 <= distance <= distances[-1] - .012), None)
    checks = []
    if mid is None or distances[-1] < .035:
        return {"status": "unknown", "checkpoints": checks}
    for i in (mid, len(poses) - 1):
        obs = observations[i]
        current = poses[i]
        moved = (surface - initial[:3, 3]) @ (current[:3, :3] @ initial[:3, :3].T).T + current[:3, 3]
        view, masks, robot = sam3_grasp.observe(primitives, obs, camera, target.query)
        if robot is None:
            continue
        clean = sam3_grasp.clean_masks(masks, robot)
        rest = sam3_grasp.expected_region(view, surface, robot)
        carried = sam3_grasp.expected_region(view, moved, robot)
        carried_id, carry_status, carry_overlap = sam3_grasp.associate(carried, clean)
        if (rest is None or carried is None or sam3_grasp.iou(rest, carried) > .50
                or carry_status != "matched" or carry_overlap < .60):
            continue
        check = sam3_grasp.lift_appearance(obs, camera, rest, clean, carried_id, source)
        if check is not None:
            checks.append({"lift_mm": float(distances[i] * 1000), "carry_overlap": carry_overlap, **check})
    # At least one checkpoint must actually identify a visually different
    # resting candidate, rather than depend on two missed detections.
    confirmed = (len(checks) == 2 and all(check["supports_carry"] for check in checks)
                 and any(check["rest_chroma_distance"] is not None for check in checks))
    contradiction = len(checks) == 2 and all(check["carry_chroma_distance"] >= 20 for check in checks)
    return {"status": "confirmed" if confirmed else "unknown", "source_chroma": source.tolist(),
            "checkpoints": checks, "carry_appearance_conflict": contradiction}


def choose_preclose_view(primitives, target, arm, observation):
    """Choose from current evidence only; no post-action image or label is read."""
    from .preclose_tracking import seed_current_target
    other = "right" if arm == "left" else "left"
    candidates = []
    chosen, best_count = None, 0
    for camera in ("cam_head", f"cam_{arm}_wrist", f"cam_{other}_wrist"):
        rgb = (tools._camera(observation, camera) or {}).get("color")
        if rgb is None:
            candidates.append(dict(camera=camera, reason="missing_preclose_image"))
            continue
        try:
            view, masks, robot = sam3_grasp.observe(primitives, observation, camera, target.query)
            if view is None or robot is None:
                candidates.append(dict(camera=camera, reason="missing_calibration_or_robot_state"))
                continue
            expected = sam3_grasp.expected_region(view, target.surface, robot)
            seeds, gate = seed_current_target(rgb, masks, expected, robot)
            candidates.append(dict(camera=camera, **gate))
            if seeds is not None and len(seeds) > best_count:
                chosen, best_count = camera, len(seeds)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            candidates.append(dict(camera=camera, reason=type(exc).__name__))
    return chosen, dict(selected_camera=chosen, candidates=candidates,
                        criterion="maximum uniquely-associated preclose seed count")


def selected_motion(primitives, target, arm, observations, *, camera=None, motion_start=0):
    if camera is None and os.environ.get("PYRUA_LIFT_VIEW") == "auto" and target is not None and observations:
        chosen, selection = choose_preclose_view(primitives, target, arm, observations[0])
        if chosen is None:
            return dict(status="unknown", reason="no_seedable_preclose_view", view_selection=selection)
        report = _selected_motion_camera(primitives, target, arm, observations,
                                         camera=chosen, motion_start=motion_start)
        report["view_selection"] = selection
        return report
    return _selected_motion_camera(primitives, target, arm, observations,
                                   camera=camera, motion_start=motion_start)


def _selected_motion_camera(primitives, target, arm, observations, *, camera=None, motion_start=0):
    """Track only points seeded on the pre-close instance mask."""
    backend = os.environ.get("PYRUA_LIFT_TRACKER", "lk")
    camera = camera or ("cam_head" if backend == "cotracker3" else f"cam_{arm}_wrist")
    views, images, poses, aligned, rgb_frames = [], [], [], [], []
    for obs in observations:
        shown = tools._shown(obs)
        view = tools._view(camera, shown)
        color = (tools._camera(obs, camera) or {}).get("color")
        joints = shown.get(f"{arm}_arm_joint_state")
        if view is None or color is None or joints is None:
            continue
        aligned.append(obs)
        views.append(view)
        rgb_frames.append(np.asarray(color)[..., :3])
        images.append(cv2.cvtColor(rgb_frames[-1], cv2.COLOR_RGB2GRAY))
        poses.append(kin.fk(arm, joints))
    report = {"status": "unknown", "camera": camera, "frames": len(images), "tracker": backend}
    if backend not in ("lk", "cotracker3"):
        return {**report, "reason": "unsupported_tracker"}
    if (backend == "cotracker3" or os.environ.get("PYRUA_LIFT_VIEW") == "auto") and len(aligned) != len(observations):
        return {**report, "reason": "missing_clip_frame"}
    if len(images) < 3 or aligned[0] is not observations[0]:
        return report
    if not 0 <= motion_start < len(observations):
        raise ValueError('Closure reference must be an observed frame')
    reference = observations[motion_start]
    motion_start = next((i for i, obs in enumerate(aligned) if obs is reference), None)
    if motion_start is None:
        return {**report, 'reason': 'missing_closure_reference'}
    view, masks, robot = sam3_grasp.observe(primitives, observations[0], camera, target.query)
    if robot is None:
        return report
    if backend == "cotracker3" or os.environ.get("PYRUA_PRECLOSE_SEEDING") == "1" or os.environ.get("PYRUA_LIFT_VIEW") == "auto":
        # Keep the visible part; overlap with a conservative robot capsule must
        # not erase the whole independently segmented target.
        masks = [np.asarray(mask, dtype=bool) & ~robot for mask in masks]
    else:
        masks = sam3_grasp.clean_masks(masks, robot)
    index, _, overlap = sam3_grasp.associate(sam3_grasp.expected_region(view, target.surface, robot), masks)
    report["seed_overlap"] = overlap
    if index is None or overlap < .40:
        seed_mask, transfer = bound_seed_mask(primitives, target, observations[0], camera, view, robot, masks)
        report['seed_transfer'] = transfer
        if seed_mask is None:
            return report
    else:
        seed_mask = masks[index]
    rows, cols = np.nonzero(seed_mask)
    xy, valid_surface = view.on_plane(rows, cols, target.top_z)
    surface = np.column_stack((xy[valid_surface], np.full(valid_surface.sum(), target.top_z)))
    if len(surface) < 20:
        return report
    if backend == "cotracker3" or os.environ.get("PYRUA_PRECLOSE_SEEDING") == "1" or os.environ.get("PYRUA_LIFT_VIEW") == "auto":
        from .preclose_tracking import seed_current_target
        # seed_mask came from the fresh pre-close segmentation and the identity
        # association above, including the independent-camera transfer guard.
        seeds, report["preclose_seeding"] = seed_current_target(
            rgb_frames[0], [seed_mask], seed_mask, robot)
    else:
        interior = cv2.erode(seed_mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        seeds = cv2.goodFeaturesToTrack(images[0], 60, .008, 4, mask=interior)
    if seeds is not None and len(seeds) >= 5:
        if backend == "cotracker3":
            from .cotracker_tracking import track_clip
            started = time.perf_counter()
            try:
                tracks, visibility = track_clip(np.stack(rgb_frames), seeds[:, 0])
                report.update(point_motion(views, images, poses, seeds, target.top_z,
                                          motion_start=motion_start, tracks=tracks, visibility=visibility))
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                return {**report, "reason": "cotracker_unavailable", "error": str(exc)[:300]}
            finally:
                report["tracking_seconds"] = time.perf_counter() - started
        else:
            report.update(point_motion(views, images, poses, seeds, target.top_z, motion_start=motion_start))
    if report["status"] == "unknown":
        check = appearance_motion(primitives, target, aligned, camera, seed_mask, surface, poses)
        report.update(appearance=check, status=check["status"])
    return report


def point_motion(views, images, poses, seeds, top_z, *, motion_start=0, tracks=None, visibility=None):
    if not 0 <= motion_start < len(images):
        raise ValueError('Motion reference must be an observed frame')
    if tracks is not None:
        tracks = np.asarray(tracks, dtype=np.float32)
        visibility = np.asarray(visibility, dtype=bool)
        if tracks.shape != (len(images), len(seeds), 2) or visibility.shape != tracks.shape[:2]:
            raise ValueError('Tracks must preserve frame and seed alignment')
    pixels = seeds[:, 0]
    xy, valid = views[0].on_plane(pixels[:, 1], pixels[:, 0], top_z)
    world = np.column_stack((xy, np.full(len(xy), top_z)))
    if tracks is not None:
        valid &= visibility[0] & np.isfinite(tracks[0]).all(axis=1)
    previous = seeds
    checkpoints = []
    flow_trace = []
    initial = poses[0]
    baseline = None
    active_anchor = None
    for i, image in enumerate(images[1:], 1):
        # Use free image tracking, without initializing the flow at either hypothesis.
        if tracks is not None:
            tracked = tracks[i, :, None, :]
            # Loss of visibility invalidates that point for this proof. Reappearance
            # cannot silently re-establish the original selected identity.
            valid &= visibility[i] & np.isfinite(tracks[i]).all(axis=1)
            valid &= (tracks[i] >= 0).all(axis=1) & (tracks[i] < [image.shape[1], image.shape[0]]).all(axis=1)
        else:
            options = dict(winSize=(19, 19), maxLevel=3)
            tracked, found, error = cv2.calcOpticalFlowPyrLK(images[i - 1], image, previous, None, **options)
            if tracked is None:
                break
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(image, images[i - 1], tracked, None, **options)
            if back is None:
                break
            valid &= (found.ravel().astype(bool) & reverse.ravel().astype(bool) & (error.ravel() <= 20)
                      & (np.linalg.norm((back - previous)[:, 0], axis=1) < 1.5))
        flow_trace.append({'frame': i, 'valid_points': int(valid.sum())})
        previous = tracked
        if valid.sum() < 5:
            break
        current = poses[i]
        if i <= motion_start:
            if i == motion_start:
                # Preserve identities and all LK validity decisions through closure.
                # Only the rigid-motion reference starts after fingers have closed:
                # the object can settle during contact without slipping during lift.
                xy, forward = views[i].on_plane(tracked[:,0,1], tracked[:,0,0], top_z)
                valid &= forward
                world = np.column_stack((xy, np.full(len(xy), top_z)))
                initial = current
            continue
        lift = kin.tcp(current)[2] - kin.tcp(initial)[2]
        if lift < .015:
            continue
        moved = (world - initial[:3, 3]) @ (current[:3, :3] @ initial[:3, :3].T).T + current[:3, 3]
        rest_r, rest_c, rest_d = views[i].project(world)
        move_r, move_c, move_d = views[i].project(moved)
        keep = valid & (rest_d > .02) & (move_d > .02)
        if keep.sum() < 5:
            continue
        rest = np.column_stack((rest_c, rest_r))[keep]
        carry = np.column_stack((move_c, move_r))[keep]
        actual = tracked[:, 0][keep]
        gap = np.linalg.norm(rest - carry, axis=1)
        if np.median(gap) < 7:
            continue
        rest_error = np.linalg.norm(actual - rest, axis=1)
        carry_error = np.linalg.norm(actual - carry, axis=1)
        carry_residual = tracked[:, 0] - np.column_stack((move_c, move_r))
        rest_residual = tracked[:, 0] - np.column_stack((rest_c, rest_r))
        if baseline is None:
            baseline = carry_residual, rest_residual, lift
        reference_carry, reference_rest, reference_lift = baseline
        incremental_carry = np.linalg.norm(carry_residual - reference_carry, axis=1)
        incremental_rest = np.linalg.norm(rest_residual - reference_rest, axis=1)
        follows = (keep & (np.linalg.norm(carry_residual, axis=1) < 18.) & (incremental_carry < 3.)
                   & (incremental_rest > 9.) & (np.linalg.norm(rest_residual, axis=1) > 18.))
        if (i == len(images) - 1 and lift - reference_lift >= .030 and follows.sum() >= 8
                and follows.sum() >= .65 * keep.sum()):
            active_anchor = {"pixels_xy": tracked[:, 0][follows].tolist(), "rest_xyz": world[follows].tolist()}
        checkpoints.append({"frame": i, "points": int(keep.sum()), "lift_mm": float(lift * 1000),
                            "carry_px": float(np.median(carry_error)), "rest_px": float(np.median(rest_error)),
                            "carry_fraction": float(np.mean((carry_error < 5) & (carry_error + 4 < rest_error))),
                            "rest_fraction": float(np.mean((rest_error < 5) & (rest_error + 4 < carry_error)))})
    report = {"status": "unknown", "checkpoints": checkpoints, "seed_points": len(seeds),
              "surviving_points": int(valid.sum()), 'motion_reference_frame': motion_start,
              'flow_trace': flow_trace}
    if active_anchor is not None:
        report["active_anchor"] = active_anchor
    if len(checkpoints) >= 2 and checkpoints[-1]["frame"] == len(images) - 1 and checkpoints[-1]["lift_mm"] >= 30:
        for hypothesis, status in (("rest", "stationary"), ("carry", "confirmed")):
            fractions = [check[f"{hypothesis}_fraction"] for check in checkpoints]
            if min(fractions[-2:]) >= .75 and min(fractions) >= .60:
                report["status"] = status
    return report


def verify_after_wrist_shift(before, after, camera, anchor):
    """Check that the selected tracks stay with a moving wrist, versus a fixed scene point."""
    images, views = [], []
    for obs in (before, after):
        color = (tools._camera(obs, camera) or {}).get("color")
        view = tools._view(camera, tools._shown(obs))
        if view is None or color is None:
            return {"status": "unknown"}
        views.append(view)
        images.append(cv2.cvtColor(np.asarray(color)[..., :3], cv2.COLOR_RGB2GRAY))
    seed = np.asarray(anchor["pixels_xy"], dtype=np.float32).reshape(-1, 1, 2)
    points, good, error = cv2.calcOpticalFlowPyrLK(*images, seed, None)
    if points is None:
        return {"status": "unknown"}
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(*images[::-1], points, None)
    if back is None:
        return {"status": "unknown"}
    world = np.asarray(anchor["rest_xyz"])
    r0, c0, _ = views[0].project(world)
    r1, c1, _ = views[1].project(world)
    rest = np.column_stack((c1 - c0, r1 - r0))
    motion = (points - seed)[:, 0]
    valid = good.ravel().astype(bool) & reverse.ravel().astype(bool) & (error.ravel() < 18)
    valid &= np.linalg.norm((back - seed)[:, 0], axis=1) < 1.5
    moved = (valid & (np.linalg.norm(motion, axis=1) <= 4.)
             & (np.linalg.norm(motion - rest, axis=1) >= 10.))
    count = int(moved.sum())
    return {"status": "confirmed" if count >= 8 and count >= .75 * len(seed) else "unknown",
            "co_moving_tracks": count, "seed_tracks": len(seed)}
