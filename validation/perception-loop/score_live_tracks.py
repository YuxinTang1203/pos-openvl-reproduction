"""Post-exit accuracy of production PnP updates from logged material-point IDs.

No track is rerun or filtered using truth. Anchors require logged original
pixels, or a traceable source-role correspondence in older logs. Unlogged 2D
bootstrap anchors stay unscorable. This evaluates material identity, not grasp
confirmation.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from score_live_correspondence import rows
from score_mesh_correspondence import load_mesh, hits
from pyrualean.hosts import robodojo_sight as sight, robodojo_kinematics as kin


def resolve_anchor(packets, token, camera, before_step):
    parts = token.rsplit(':', 2)
    if len(parts) != 3 or not parts[-1].isdigit():
        return None
    evidence, index = parts[-2], int(parts[-1])
    matches = {}
    for packet in packets:
        if packet['step'] > before_step or packet.get('evidence_id', '')[:12] != evidence:
            continue
        # A shared packet can contain two objects. Without a logged role->ID
        # mapping, do not guess which one supplied this material identity.
        if packet.get('destination', {}).get('constraints'):
            continue
        constraints = packet.get('source', {}).get('constraints', [])
        if index >= len(constraints):
            continue
        fit = constraints[index]
        if fit.get('status') != 'ok' or camera not in fit.get('cameras', []):
            continue
        side = fit['cameras'].index(camera)
        pixel = fit.get('source_rc' if side == 0 else 'target_rc')
        if pixel is not None:
            matches[(packet['step'], tuple(pixel))] = (packet['step'], pixel)
    return next(iter(matches.values())) if len(matches) == 1 else None


def camera_view(frame, camera):
    if camera == 'cam_head':
        return sight.head_view()
    arm = 'left' if camera == 'cam_left_wrist' else 'right'
    pose = kin.fk(arm, frame['joints'][arm])
    return sight.wrist_view([*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])])


def event_anchor(event, index, packets):
    if 'reference_pixels_rc' in event:
        assert event['reference_step'] <= event['before_step']
        assert len(event['reference_pixels_rc']) == len(event['tracked_ids'])
        return event['reference_step'], event['reference_pixels_rc'][index]
    return resolve_anchor(packets,event['tracked_ids'][index],event['camera'],event['before_step'])


def material_error(mesh, label, first, current, camera, pixel, measured):
    view = camera_view(first, camera)
    rotation = kin.rot_from_quat(first['orientations'][label])
    origin = (view.pos-np.asarray(first['positions'][label])) @ rotation
    local = hits(mesh, origin[None], (view.rays(*pixel) @ rotation)[None])[0]
    if not np.isfinite(local).all():
        return None
    expected = local @ kin.rot_from_quat(current['orientations'][label]).T + current['positions'][label]
    return float(1000*np.linalg.norm(np.asarray(measured)-expected))


def summarize(points):
    errors = [p['error_mm'] for p in points if p.get('error_mm') is not None]
    return dict(measured_points=len(points), scored_points=len(errors),
        correct_2mm=sum(e<=2 for e in errors), correct_5mm=sum(e<=5 for e in errors),
        correct_10mm=sum(e<=10 for e in errors),
        median_error_mm=float(np.median(errors)) if errors else None,
        p95_error_mm=float(np.percentile(errors,95)) if errors else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--robodojo',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    result=dict(scope=__doc__,visibility='No independent visibility claim: these are the exact points used by production PnP, including possible occluded predictions.',episodes=[])
    for score_path in sorted(args.run.rglob('scored.json')):
        episode=score_path.parent;scored=json.loads(score_path.read_text())
        if not (episode/'result.json').exists():
            raise ValueError('Only score an exited policy')
        events=rows(episode/'general_harness/events.jsonl')
        tracks=[e for e in events if e.get('event',e.get('type'))=='continuous_perception']
        poses=[e for e in tracks if e.get('geometry',{}).get('status')=='ok']
        row=dict(episode=str(episode),case=scored['case'],mode=scored['mode'],seed=scored['eval_seed'],
                 tracking_calls=len(tracks),pose_updates=len(poses),updates=[])
        all_points=[]
        if poses:
            label=scored.get('selected_offline')
            layout=json.loads((args.robodojo/'Assets/Eval_Layout/RoboDojo/arx_x5'/str(scored['eval_seed'])/f"{scored['task']}_{scored['layout']}.json").read_text())
            selected=next((x for group in layout['Rigid'].values() for x in group if x.get('label')==label),None)
            if selected is None or not np.allclose(selected['scale'],1):
                row['unscorable_reason']='missing selected instance or unsupported scale'
                row['summary']=None;result['episodes'].append(row);continue
            asset=args.robodojo/'Assets/Object/RoboDojo/Rigid'/selected['category']/f"{selected['category_idx']:05d}"/'object.usdz'
            try:
                mesh,provenance=load_mesh(asset)
            except ValueError as exc:
                row.update(label=label,unscorable_reason=str(exc),summary=None)
                result['episodes'].append(row);continue
            row.update(label=label,asset=provenance)
            truth={r['step']:r for r in rows(episode/'bench/native-feedback-truth.jsonl')}
            packets=[e['packet'] for e in rows(episode/'observation_phases/events.jsonl') if e.get('type')=='paired_measurement']
            for event in poses:
                geometry=event['geometry'];points=[]
                for index,measured in zip(geometry['inlier_indices'],geometry['anchor_xyz_m'],strict=True):
                    token=event['tracked_ids'][index]
                    anchor=event_anchor(event,index,packets)
                    point=dict(id=token,measured_xyz_m=measured,error_mm=None)
                    if anchor is None:
                        point['unscorable_reason']='no unambiguous logged source pixel'
                    else:
                        step,pixel=anchor
                        point.update(reference_step=step,reference_pixel_rc=pixel,
                            error_mm=material_error(mesh,label,truth[step],truth[event['after_step']],event['camera'],pixel,measured))
                    points.append(point)
                all_points.extend(points)
                row['updates'].append(dict(before_step=event['before_step'],after_step=event['after_step'],
                    camera=event['camera'],points=points,summary=summarize(points)))
        row['summary']=summarize(all_points);result['episodes'].append(row)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps([{e['episode']:e['summary']} for e in result['episodes']],indent=2))


if __name__=='__main__':
    main()
