"""Completed short-clip observations, stored only in the existing ObjectState."""
import numpy as np

from .cotracker_tracking import track_clip
from .temporal_geometry import pose_from_tracks
from .phase_geometry import triangulate_point
from .object_state import measurement_record
from .hosts import robodojo_tools as tools


def current_visibility(view, camera, state, rc, reported):
    """A model's visible flag cannot override the calibrated robot silhouette."""
    from .hosts import robodojo_sight as sight
    from .visible_correspondence import contains
    rc = np.asarray(rc)
    visible = (np.asarray(reported, bool).copy() & np.isfinite(rc).all(1)
               & (rc >= 0).all(1) & (rc < view.shape).all(1))
    checked = all(key in state for arm in ('left','right') for key in
                  (arm+'_arm_joint_state',arm+'_ee_pose',arm+'_ee_joint_state'))
    if checked:
        own = 'left' if camera == 'cam_left_wrist' else 'right' if camera == 'cam_right_wrist' else None
        robot = sight.robot_pixels(view,state,own=own,scale=1.,between=False)
        candidates = np.flatnonzero(visible)
        visible[candidates] &= ~contains(robot,rc[candidates])
    return visible, checked


def update_tracks(primitives, frames, *, open_hand=False, tracker=track_clip):
    memory = primitives.instance_geometry
    identity = getattr(primitives, 'active_instance_id', None)
    obj = memory.records.get(identity, {})
    reports = []
    if not frames:
        return [dict(instance_id=identity,status='unknown',reason='no_continuous_frames',visible_points=0)]
    if not obj.get('tracked_anchors'):
        return [dict(instance_id=identity,status='unknown',reason='no_instance_anchors',visible_points=0,
                     after_step=frames[-1]['native_step'])]
    for camera, anchors in obj.get('tracked_anchors', {}).items():
        anchors['allow_static'] = anchors.get('allow_static', False) and open_hand and obj.get('holder') is None
        clip = [*anchors.pop('pending_frames', []),
                *[f for f in frames if tools._camera(f, camera) is not None]]
        if not clip:
            continue
        steps = [anchors['step'], *[f['native_step'] for f in clip]]
        report = dict(instance_id=identity, camera=camera, before_step=steps[0], after_step=steps[-1],
                      status='unknown', visible_points=0, native_steps=steps)
        if len(steps) == 2 and steps[1] == steps[0]+1:
            anchors['pending_frames'] = clip
            reports.append({**report, 'reason': 'awaiting_short_clip'})
            continue
        if not 3 <= len(steps) <= 64 or not np.all(np.diff(steps) == 1):
            reports.append({**report, 'reason': 'noncontiguous_or_short_clip'})
            continue
        selected = np.flatnonzero(anchors['visible'])
        if not len(selected):
            reports.append({**report, 'reason': 'no_visible_anchor_queries'})
            continue
        video = np.stack([anchors['rgb'], *[tools._camera(f, camera)['color'] for f in clip]])[..., :3]
        xy, visible = tracker(video, anchors['pixels_rc'][selected, ::-1],
                              device=getattr(primitives, 'temporal_device', 'cuda'))
        shown = tools._shown(clip[-1])
        view = tools._view(camera, shown)
        visible[-1], occlusion_checked = current_visibility(view,camera,shown,xy[-1,:,::-1],visible[-1])
        reconstructed = 0
        if anchors['allow_static'] and anchors.get('reference_view') is not None:
            for local_index, index in enumerate(selected):
                if not visible[-1, local_index] or np.isfinite(anchors['xyz_reference_m'][index]).all():
                    continue
                # Keep the original calibrated keyframe while depth is unknown.
                # Successive small camera moves can then accumulate parallax.
                point = triangulate_point([anchors['reference_view'],view],
                    [anchors['reference_pixels_rc'][index],xy[-1,local_index,::-1]],
                    pixel_sigma_px=2., min_ray_angle_deg=5., max_reprojection_px=4., max_std_m=.020)
                if point['status'] == 'ok':
                    anchors['xyz_reference_m'][index] = point['xyz_m']
                    reconstructed += 1
        fit = pose_from_tracks(view, anchors['xyz_reference_m'][selected], xy[-1, :, ::-1], visible[-1])
        anchors['pixels_rc'][selected] = xy[-1, :, ::-1]
        anchors['visible'][selected] = visible[-1]
        anchors['rgb'] = np.array(video[-1], copy=True)
        anchors['step'] = steps[-1]
        anchors['view'] = view
        report.update(reason=fit['reason'], geometry=fit, visible_points=int(visible[-1].sum()),
                      triangulated_points=reconstructed, static_assumption=anchors['allow_static'],
                      robot_occlusion_checked=occlusion_checked,
                      reference_step=anchors['reference_step'],
                      reference_pixels_rc=anchors['reference_pixels_rc'][selected].tolist(),
                      tracked_ids=[anchors['ids'][i] for i in selected], status='observed')
        points, method = None, None
        if fit['status'] == 'ok':
            points, method = np.asarray(fit['anchor_xyz_m']), 'cotracker3_anchor_pnp'
        elif reconstructed:
            current = anchors['xyz_reference_m'][selected]
            points = current[visible[-1] & np.isfinite(current).all(1)]
            method = 'cotracker3_static_triangulation'
        if points is not None:
            reading = dict(status='ok', geometry_kind='visible_surface', xyz_m=np.median(points, axis=0).tolist(),
                           points_xyz_m=points.tolist(), method=method, observability='visible',
                           actionable=False, usable_for_view=True, usable_for_contact=False,
                           uncertainty_model='conditional_on_initial_anchor_and_rigid_track_identity')
            memory.ingest(measurement_record(reading, instance=identity, feature_key='visible:tracked',
                step=steps[-1], evidence=f'track:{camera}:{anchors["evidence_id"]}:{steps[-1]}'))
        reports.append(report)
    return reports
