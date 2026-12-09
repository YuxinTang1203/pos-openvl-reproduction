"""Post-exit accuracy of actual runtime correspondences, never a policy import.

Uses recorded rigid poses, FK camera calibration, and original asset triangles.
Visibility is a self-occlusion/robot proxy, not exact full-scene depth. Duplicate
source/grasp references to the same correspondence count only once per packet.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from score_mesh_correspondence import load_mesh, hits
from pyrualean.hosts import robodojo_sight as sight, robodojo_kinematics as kin
from pyrualean.visible_correspondence import contains


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def attach_public_grippers(truth, public):
    """Use recorded openings only at an aligned initial or returned sensor frame."""
    step, value = public.get('environment_steps'), public.get('value')
    initial = (public.get('relation') == 'cached_before_action_not_refreshed'
               and step == 0 and isinstance(value,dict) and value.get('step') == 0)
    if ((public.get('relation') != 'returned_action_observation' and not initial)
            or step not in truth or not isinstance(value,dict)):
        return False
    if not all(arm in value and np.allclose(value[arm]['joints'],truth[step]['joints'][arm],atol=1e-6)
               for arm in ('left','right')):
        return False
    truth[step]['grippers'] = {arm:value[arm]['gripper'] for arm in ('left','right')}
    return True


def camera_at(frame, camera):
    state = {}
    for arm in ('left', 'right'):
        pose = kin.fk(arm, frame['joints'][arm])
        state[arm+'_arm_joint_state'] = frame['joints'][arm]
        state[arm+'_ee_pose'] = [*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]
        state[arm+'_ee_joint_state'] = frame['grippers'][arm]
    arm = 'left' if 'left' in camera else 'right' if 'right' in camera else None
    view = sight.head_view() if arm is None else sight.wrist_view(state[arm+'_ee_pose'])
    robot = sight.robot_pixels(view, state, own=arm, scale=1., between=False)
    return view, robot


def unique_matches(packet):
    seen = set()
    for role in ('source', 'grasp'):
        references = packet.get('temporal_references', {}).get('source', [])
        for fit in packet.get(role, {}).get('constraints', []):
            if fit.get('status') != 'ok' or not all(k in fit for k in ('source_rc','target_rc','cameras')):
                continue
            steps, cameras = [], []
            for name in fit['cameras']:
                if name.startswith('previous:'):
                    reference = next(r for r in references
                                     if r.get('frame_key', 'previous:'+r['camera']) == name)
                    name, step = reference['camera'], reference['step']
                else:
                    step = packet['step']
                steps.append(step)
                cameras.append(name)
            key = json.dumps([steps, cameras, fit['source_rc'], fit['target_rc']])
            if key not in seen:
                seen.add(key)
                yield fit, steps, cameras


def score_match(mesh, label, frames, cameras, fit):
    views, robot_masks = zip(*(camera_at(frame, camera) for frame, camera in zip(frames, cameras)))
    rotations = [kin.rot_from_quat(frame['orientations'][label]) for frame in frames]
    positions = [np.array(frame['positions'][label]) for frame in frames]
    query = np.array(fit['source_rc'])
    eye = (views[0].pos-positions[0]) @ rotations[0]
    local = hits(mesh, eye[None], (views[0].rays(*query) @ rotations[0])[None])[0]
    result = dict(source_hits_selected_instance=bool(np.isfinite(local).all()),
                  eligible=False, error_mm=None, error_px=None)
    if not result['source_hits_selected_instance']:
        return result
    expected, visible = [], []
    for v, robot, rotation, position in zip(views, robot_masks, rotations, positions):
        world = local @ rotation.T + position
        row, col, depth = v.project(world)
        rc = np.array([row, col])
        eye = (v.pos-position) @ rotation
        intersection = hits(mesh, eye[None], (local-eye)[None])[0]
        visible.append(bool(np.isfinite(intersection).all() and np.linalg.norm(intersection-local)<1e-5
            and depth>0 and np.all(rc>=0) and np.all(rc<v.shape) and not contains(robot, [rc])[0]))
        expected.append((world, rc))
    result.update(eligible=all(visible), visible_in_views=visible,
        error_mm=float(1000*np.linalg.norm(np.array(fit['xyz_m'])-expected[0][0])),
        error_px=float(np.linalg.norm(np.array(fit['target_rc'])-expected[1][1])))
    return result


def summary(points):
    eligible = [p for p in points if p['eligible']]
    errors = [p['error_mm'] for p in points if p['error_mm'] is not None]
    return dict(accepted_unique_anchors=len(points),
        source_hits_selected_instance=sum(p['source_hits_selected_instance'] for p in points),
        eligible_visible_anchors=len(eligible),
        correct_2px=sum(p['error_px']<=2 for p in eligible),
        correct_5px=sum(p['error_px']<=5 for p in eligible),
        correct_2mm=sum(p['error_mm']<=2 for p in eligible),
        correct_5mm=sum(p['error_mm']<=5 for p in eligible),
        correct_10mm=sum(p['error_mm']<=10 for p in eligible),
        all_hit_error_median_mm=float(np.median(errors)) if errors else None,
        all_hit_error_p95_mm=float(np.percentile(errors,95)) if errors else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--robodojo', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    protocol_path=args.run/'protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    result = dict(visibility='Mesh self-occlusion and calibrated robot proxy; no full-scene depth.',
        scope='Actual accepted runtime anchors; role duplicates removed. No accuracy claim for unmeasured queries.',episodes=[])
    for path in sorted(args.run.rglob('scored.json')):
        scored, episode = json.loads(path.read_text()), path.parent
        if not (episode/'result.json').exists():
            raise ValueError('Accuracy labels may only be read after a policy exits')
        packets_raw=[e['packet'] for e in rows(episode/'observation_phases/events.jsonl')
                     if e.get('type')=='paired_measurement']
        accepted_count=sum(len(list(unique_matches(p))) for p in packets_raw)
        if not accepted_count:
            result['episodes'].append(dict(episode=str(episode),case=scored['case'],mode=scored['mode'],
                seed=scored['eval_seed'],label=scored['selected_offline'],asset=None,
                packets=[dict(step=p['step'],points=[],summary=summary([])) for p in packets_raw],
                summary=summary([])))
            continue
        layout_path = args.robodojo/'Assets/Eval_Layout/RoboDojo/arx_x5'/str(scored['eval_seed'])/f"{scored['task']}_{scored['layout']}.json"
        label = scored['selected_offline']
        if label is None:
            requested=protocol.get('evaluator_labels',{}).get(scored['case'],{}).get(str(scored['eval_seed']))
            label=requested if requested!='selected' else None
        layout = json.loads(layout_path.read_text())
        selected = next((item for group in layout['Rigid'].values() for item in group
                         if label is not None and item.get('label')==label),None)
        if selected is None:
            result['episodes'].append(dict(episode=str(episode),case=scored['case'],mode=scored['mode'],
                seed=scored['eval_seed'],label=label,unscorable_reason='no_independently_identified_instance',
                packets=[],summary=None))
            continue
        if not np.allclose(selected['scale'], 1):
            raise ValueError('Scaled asset needs explicit evaluator support')
        asset = args.robodojo/'Assets/Object/RoboDojo/Rigid'/selected['category']/f"{selected['category_idx']:05d}"/'object.usdz'
        try:
            mesh, provenance = load_mesh(asset)
        except ValueError as exc:
            result['episodes'].append(dict(episode=str(episode),case=scored['case'],mode=scored['mode'],
                seed=scored['eval_seed'],label=label,unscorable_reason=str(exc),
                accepted_unique_anchors=accepted_count,packets=[],summary=None))
            continue
        truth = {e['step']:e for e in rows(episode/'bench/native-feedback-truth.jsonl')}
        # Missing gripper opening must not silently become a closed-gripper
        # occlusion mask. Only use same-step public sensor state with matching
        # joints, never a command or interpolated closure ratio.
        for state_path in (episode/'openvl_visual').glob('visual_history_state*.json'):
            public = json.loads(state_path.read_text())
            attach_public_grippers(truth, public)
        packets, all_points = [], []
        for event in rows(episode/'observation_phases/events.jsonl'):
            if event.get('type') != 'paired_measurement':
                continue
            packet, points = event['packet'], []
            for fit, steps, cameras in unique_matches(packet):
                point = score_match(mesh,label,[truth[s] for s in steps],cameras,fit)
                point.update(steps=steps,cameras=cameras,source_rc=fit['source_rc'],target_rc=fit['target_rc'],
                             measured_xyz_m=fit['xyz_m'],method=fit.get('method'))
                points.append(point)
            all_points.extend(points)
            packets.append(dict(step=packet['step'], points=points, summary=summary(points)))
        result['episodes'].append(dict(episode=str(episode),case=scored['case'],mode=scored['mode'],
            seed=scored['eval_seed'],label=label,asset=provenance,packets=packets,summary=summary(all_points)))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps([{e['episode']:e['summary']} for e in result['episodes']],indent=2))


if __name__ == '__main__':
    main()
