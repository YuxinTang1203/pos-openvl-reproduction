"""Follow selected RGB points through the lift and compare two rigid-motion hypotheses."""
from contextlib import contextmanager
from copy import deepcopy

import cv2
import numpy as np

from . import sam3_grasp
from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools


@contextmanager
def capture_lift_frames(primitives, arm, observations):
    """Keep the bound action's sensor frames without changing its commands."""
    previous = getattr(primitives, "contact_frame", None)
    other = "left" if arm == "right" else "right"
    cameras = ("cam_head", f"cam_{arm}_wrist", f"cam_{other}_wrist")

    def record(obs):
        if len(observations) >= 32:
            return
        images = {}
        for camera in cameras:
            frame = tools._camera(obs, camera)
            if frame and frame.get("color") is not None:
                images[camera] = {"color": np.array(frame["color"], copy=True)}
        if images:
            observations.append(dict(image_state=deepcopy(tools._shown(obs)), vision=images))

    def capture(obs):
        if previous is not None:
            previous(obs)
        record(obs)

    primitives.contact_frame = capture
    try:
        if not observations:
            record(tools._obs(primitives))
        yield
    finally:
        primitives.contact_frame = previous


def bound_seed_mask(primitives, target, observation, camera, view, robot, masks, *, allow_point_prompt=True,
                    projected_match=None):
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
    if not allow_point_prompt:
        if projected_match is not None:
            return masks[projected_match], {**log, 'reason': 'bound_source_and_unique_wrist_projection'}
        return None, {**log, 'reason': 'no_mask_at_bound_anchor'}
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


def selected_motion(primitives, target, arm, observations, *, camera=None, motion_start=0, short_lift=False,
                    pivot_tracks=None):
    """Track only points seeded on the pre-close instance mask."""
    camera = camera or f"cam_{arm}_wrist"
    views, images, poses, aligned, occlusions = [], [], [], [], []
    for obs in observations:
        shown = tools._shown(obs)
        view = tools._view(camera, shown)
        color = (tools._camera(obs, camera) or {}).get("color")
        joints = shown.get(f"{arm}_arm_joint_state")
        if view is None or color is None or joints is None:
            continue
        aligned.append(obs)
        views.append(view)
        images.append(cv2.cvtColor(np.asarray(color)[..., :3], cv2.COLOR_RGB2GRAY))
        poses.append(kin.fk(arm, joints))
        if short_lift:
            occlusions.append(sight.robot_pixels(view, shown, own=tools._WRISTS.get(camera), scale=1., between=False))
    report = {"status": "unknown", "camera": camera, "frames": len(images)}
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
    masks = sam3_grasp.clean_masks(masks, robot)
    index, _, overlap = sam3_grasp.associate(sam3_grasp.expected_region(view, target.surface, robot), masks)
    report["seed_overlap"] = overlap
    if index is None or overlap < .40:
        seed_mask, transfer = bound_seed_mask(primitives, target, observations[0], camera, view, robot, masks,
            allow_point_prompt=not short_lift,
            projected_match=index if short_lift and overlap >= .30 else None)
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
    erosion = 3 if pivot_tracks is not None else 5
    interior = cv2.erode(seed_mask.astype(np.uint8), np.ones((erosion, erosion), np.uint8))
    seeds = cv2.goodFeaturesToTrack(images[0], 60, .008, 4, mask=interior)
    if seeds is not None and len(seeds) >= 5:
        report.update(point_motion(views, images, poses, seeds, target.top_z, motion_start=motion_start,
                                   short_lift=short_lift, occlusions=occlusions, pivot_tracks=pivot_tracks))
    if report["status"] == "unknown" and not short_lift:
        check = appearance_motion(primitives, target, aligned, camera, seed_mask, surface, poses)
        report.update(appearance=check, status=check["status"])
    return report


def point_motion(views, images, poses, seeds, top_z, *, motion_start=0, short_lift=False, occlusions=(),
                 pivot_tracks=None):
    if not 0 <= motion_start < len(images):
        raise ValueError('Motion reference must be an observed frame')
    pixels = seeds[:, 0]
    xy, valid = views[0].on_plane(pixels[:, 1], pixels[:, 0], top_z)
    world = np.column_stack((xy, np.full(len(xy), top_z)))
    previous = seeds
    checkpoints = []
    flow_trace = []
    initial = poses[0]
    baseline = None
    active_anchor = None
    closure_pixels = pixels
    pivot_frames = []
    for i, image in enumerate(images[1:], 1):
        # Use free image tracking, without initializing the flow at either hypothesis.
        options = dict(winSize=(19, 19), maxLevel=3)
        tracked, found, error = cv2.calcOpticalFlowPyrLK(images[i - 1], image, previous, None, **options)
        if tracked is None:
            break
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(image, images[i - 1], tracked, None, **options)
        if back is None:
            break
        valid &= (found.ravel().astype(bool) & reverse.ravel().astype(bool) & (error.ravel() <= 20)
                  & (np.linalg.norm((back - previous)[:, 0], axis=1) < 1.5))
        if short_lift:
            h, w = images[i].shape
            tracked_xy = tracked[:, 0]
            inside = ((tracked_xy >= 0) & (tracked_xy < [w - 1, h - 1])).all(axis=1)
            x, y = np.rint(np.where(inside[:, None], tracked_xy, 0)).astype(int).T
            valid &= inside & ~occlusions[i][y, x]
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
                closure_pixels = tracked[:, 0].copy()
            continue
        lift = kin.tcp(current)[2] - kin.tcp(initial)[2]
        if lift < (.010 if short_lift else .015):
            continue
        if pivot_tracks is not None:
            pivot_frames.append((i, lift, tracked[:, 0].copy()))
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
        if np.median(gap) < (5 if short_lift else 7):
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
    if (pivot_tracks is not None and len(pivot_frames) >= 2 and pivot_frames[-1][0] == len(images) - 1
            and pivot_frames[-1][1] >= .025):
        first = next((f for f in pivot_frames if pivot_frames[-1][1] - f[1] >= .008), None)
        if first is not None:
            selected = (first, pivot_frames[-1])
            pivot_tracks.update(anchor=kin.tcp(initial), view=views[motion_start], pixels=closure_pixels[valid],
                frames=[(views[i], kin.tcp(poses[i]), lift, pixels[valid]) for i, lift, pixels in selected])
    if (len(checkpoints) >= 2 and checkpoints[-1]["frame"] == len(images) - 1
            and checkpoints[-1]["lift_mm"] >= (25 if short_lift else 30)):
        for hypothesis, status in (("rest", "stationary"), ("carry", "confirmed")):
            fractions = [check[f"{hypothesis}_fraction"] for check in checkpoints]
            if min(fractions[-2:]) >= .75 and min(fractions) >= .60:
                report["status"] = status
    return report


def pivot_lift_evidence(tracks):
    """Compare a grasp-anchored pivot to rest using withheld tracks at two heights."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    samples = []
    for camera, data in tracks.items():
        if not data:
            continue
        anchor, view, pixels = data["anchor"], data["view"], data["pixels"]
        # Use the contact height as a local depth hypothesis. Accept it only
        # if it predicts held-out RGB motion in two calibrated views.
        xy, valid = view.on_plane(pixels[:, 1], pixels[:, 0], anchor[2])
        world = np.column_stack((xy, np.full(len(xy), anchor[2])))
        valid &= np.linalg.norm(world - anchor, axis=1) <= .18
        if valid.sum() < 6:
            continue
        # Partition interleaved spatial tracks, independent of motion residual.
        ranked = np.argsort(pixels[valid, 0], kind="stable")
        world = world[valid][ranked]
        frames = [(v, tcp, lift, observations[valid][ranked]) for v, tcp, lift, observations in data["frames"]]
        samples.append((camera, anchor, view.pos, world, frames))
    if len(samples) < 2 or max(np.linalg.norm(a[2]-b[2]) for a in samples for b in samples) < .06:
        return {"status": "unknown", "reason": "insufficient_pivot_views"}

    def residuals(sample, rotation, selection, *, stationary=False):
        _, anchor, _, points, frames = sample
        model_points = points[selection]
        offsets = []
        for view, tcp, lift, pixels in frames:
            world = model_points
            if not stationary:
                revolved = Rotation.from_rotvec(rotation * (lift / frames[-1][2])).apply(model_points-anchor)
                world = revolved + tcp
            row, col, depth = view.project(world)
            offset = np.column_stack((col, row)) - pixels[selection]
            offset[depth <= .02] = 1e3
            offsets.append(offset)
        return np.asarray(offsets)

    train, held_out = slice(None, None, 2), slice(1, None, 2)

    def objective(rot):
        return np.concatenate([residuals(sample, rot, train).ravel() for sample in samples])

    fit = least_squares(objective, np.zeros(3), bounds=(-.22, .22), loss="soft_l1", max_nfev=24)
    turn = float(np.linalg.norm(fit.x))
    report = {"status": "unknown", "rotation_deg": float(np.degrees(turn)), "views": {}}
    if turn > .25:
        return {**report, "reason": "pivot_rotation_outside_bound"}
    for sample in samples:
        camera = sample[0]
        carry = np.linalg.norm(residuals(sample, fit.x, held_out), axis=2)
        rest = np.linalg.norm(residuals(sample, fit.x, held_out, stationary=True), axis=2)
        agree = ((carry <= 2.5) & (rest - carry >= np.array([[.45], [1.35]]))).all(axis=0)
        supports = (np.count_nonzero(agree) >= 3 and agree.mean() >= .60
                    and np.median(rest[-1]) >= 2.5)
        report["views"][camera] = dict(points=len(agree), supporting_points=int(agree.sum()),
            lift_mm=[frame[2]*1000. for frame in sample[-1]],
            carry_px=np.median(carry, axis=1).tolist(), rest_px=np.median(rest, axis=1).tolist(),
            supports=bool(supports))
    if sum(view["supports"] for view in report["views"].values()) >= 2:
        report["status"] = "confirmed"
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
