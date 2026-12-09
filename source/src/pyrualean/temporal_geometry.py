"""Rigid motion from tracked, previously measured material points and calibration.

The input XYZs are actual triangulated anchors, never points on an assumed
table/top plane. A moving object is estimated with PnP, not static triangulation.
"""
import cv2
import numpy as np


def pose_from_tracks(view, anchor_xyz, current_rc, visible):
    xyz = np.asarray(anchor_xyz, float).reshape(-1, 3)
    rc = np.asarray(current_rc, float).reshape(-1, 2)
    visible = np.asarray(visible, bool).reshape(-1)
    if len(xyz) != len(rc) or len(xyz) != len(visible):
        raise ValueError('Each tracked pixel must retain its original 3D anchor index')
    valid = visible & np.isfinite(xyz).all(1) & np.isfinite(rc).all(1)
    valid &= (rc >= 0).all(1) & (rc < view.shape).all(1)
    ids = np.flatnonzero(valid)
    result = dict(status='unknown', reason='insufficient_visible_3d_anchors',
                  visible_anchors=len(ids), method='tracked_anchor_pnp',
                  frame='world', usable_for_contact=False, usable_for_success=False)
    if len(ids) < 6:
        return result
    origin = xyz[ids].mean(0)
    obj = np.ascontiguousarray(xyz[ids]-origin)
    if np.linalg.svd(obj, compute_uv=False)[1] < 1e-4:
        return {**result, 'reason': 'collinear_anchors'}
    image = np.ascontiguousarray(rc[ids, ::-1])
    k = np.array([[view.fx, 0, view.cx], [0, view.fy, view.cy], [0, 0, 1.]])
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(obj, image, k, None,
        iterationsCount=100, reprojectionError=3., confidence=.99, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers) < 6:
        return {**result, 'reason': 'inconsistent_tracks'}
    keep = inliers[:, 0]
    ok, rvec, tvec = cv2.solvePnP(obj[keep], image[keep], k, None, rvec, tvec,
                                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {**result, 'reason': 'pose_refinement_failed'}
    rotation = cv2.Rodrigues(rvec)[0]
    camera_points = obj[keep] @ rotation.T + tvec.ravel()
    projected = cv2.projectPoints(obj[keep], rvec, tvec, k, None)[0][:, 0]
    residual = np.linalg.norm(projected-image[keep], axis=1)
    if (camera_points[:, 2] <= 0).any() or not np.isfinite(residual).all() or np.max(residual) > 3.:
        return {**result, 'reason': 'invalid_reprojected_pose'}
    # OpenCV optical coordinates (+z forward, +y down) to existing world frame.
    optical_to_world = view.pose @ np.diag([1., -1., -1., 1.])
    world_rotation = optical_to_world[:3, :3] @ rotation
    translation = optical_to_world[:3, 3] + optical_to_world[:3, :3] @ tvec.ravel() - world_rotation @ origin
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = world_rotation, translation
    current = xyz[ids[keep]] @ world_rotation.T + translation
    return {**result, 'status': 'ok', 'reason': None, 'inlier_indices': ids[keep].tolist(),
            'world_from_reference_world': transform.tolist(), 'anchor_xyz_m': current.tolist(),
            'reprojection_px': residual.tolist(),
            'interpretation': 'Rigid motion conditional on tracked material identity; not object center or grasp confirmation.'}
