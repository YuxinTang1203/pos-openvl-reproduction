"""Post-inference material-track scoring using recorded rigid pose and mesh.

Visibility uses mesh self-occlusion plus the existing conservative robot mask,
not an exact full-scene render. Report this limitation alongside pixel error.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from score_mesh_correspondence import load_mesh, hits
from pyrualean.hosts import robodojo_sight as sight, robodojo_kinematics as kin
from pyrualean.visible_correspondence import contains
from pyrualean.temporal_geometry import pose_from_tracks


def rigid_error(anchors,xy,reported,views,local,rotations,positions):
    fits, distances = [], []
    for t in range(1,len(views)):
        fit = pose_from_tracks(views[t],anchors,xy[t,:,::-1],reported[t])
        fits.append(fit)
        if fit['status']=='ok':
            indices = np.asarray(fit['inlier_indices'])
            expected_world = local[indices] @ rotations[t].T + positions[t]
            distances.extend((1000*np.linalg.norm(np.asarray(fit['anchor_xyz_m'])-expected_world,axis=1)).tolist())
    finite = [d for d in distances if np.isfinite(d)]
    return dict(fits=fits, accepted_frames=sum(f['status']=='ok' for f in fits),
        measured_points=len(distances), finite_truth_points=len(finite),
        correct_2mm=sum(d<=2 for d in finite), correct_5mm=sum(d<=5 for d in finite),
        correct_10mm=sum(d<=10 for d in finite),
        median_error_mm=float(np.median(finite)) if finite else None,
        p95_error_mm=float(np.percentile(finite,95)) if finite else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--truth-config',type=Path,help='Offline-only per-clip asset and instance label')
    args = p.parse_args()
    manifest = json.loads((args.dataset/'manifest.json').read_text())
    report = json.loads(args.report.read_text())
    mapping = json.loads(args.truth_config.read_text()) if args.truth_config else {}
    result = dict(assets={}, visibility='Mesh self-occlusion and robot mask at frames with recorded same-step gripper opening; other frames have unknown visibility. Not full-scene depth.', clips=[])
    for clip, inference in zip(manifest['clips'], report['clips']):
        assert clip['id'] == inference['id']
        spec = mapping.get(clip['id'],dict(label='tube1',asset='/home/hdd/tangyuxin/projects/RoboDojo/Assets/Object/RoboDojo/Rigid/test_tube/00002/object.usdz'))
        label=spec['label']
        mesh,asset=load_mesh(Path(spec['asset']))
        result['assets'][clip['id']]=dict(**asset,instance_label=label)
        all_truth = {r['step']: r for r in map(json.loads, (Path(clip['episode'])/'bench/native-feedback-truth.jsonl').read_text().splitlines())}
        openings = {}
        for path in (Path(clip['episode'])/'openvl_visual').glob('visual_history_state*.json'):
            public=json.loads(path.read_text());step=public.get('environment_steps');value=public.get('value')
            if public.get('relation')!='returned_action_observation' or step not in all_truth or not isinstance(value,dict):
                continue
            if all(a in value and np.allclose(value[a]['joints'],all_truth[step]['joints'][a],atol=1e-6)
                   for a in ('left','right')):
                openings[step]={a:value[a]['gripper'] for a in ('left','right')}
        truth = [all_truth[s] for s in clip['native_steps']]
        arm = 'left' if 'left' in clip['camera'] else 'right'
        views, robots, known = [], [], []
        for entry in truth:
            poses = {a: kin.fk(a, entry['joints'][a]) for a in ('left', 'right')}
            state = {a+'_arm_joint_state': entry['joints'][a] for a in poses}
            for a, pose in poses.items():
                state[a+'_ee_pose'] = [*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]
                if entry['step'] in openings:
                    state[a+'_ee_joint_state'] = openings[entry['step']][a]
            v = sight.wrist_view(state[arm+'_ee_pose']) if clip['camera'] != 'cam_head' else sight.head_view()
            views.append(v)
            robots.append(sight.robot_pixels(v, state, own=arm, scale=1., between=False))
            known.append(entry['step'] in openings)
        query = np.asarray(inference['queries_rc']).reshape(-1,2)
        rotations = [kin.rot_from_quat(t['orientations'][label]) for t in truth]
        positions = [np.asarray(t['positions'][label]) for t in truth]
        origin = (views[0].pos-positions[0]) @ rotations[0]
        local = hits(mesh, np.repeat(origin[None], len(query), axis=0), views[0].rays(*query.T) @ rotations[0])
        valid = np.isfinite(local).all(1)
        expected, visible = [], []
        for v, rotation, position, robot in zip(views, rotations, positions, robots):
            world = local @ rotation.T + position
            r, c, depth = v.project(world)
            rc = np.c_[r, c]
            eye = (v.pos-position) @ rotation
            first = hits(mesh, np.repeat(eye[None], valid.sum(), axis=0), local[valid]-eye)
            vis = np.zeros(len(query), bool)
            vis[valid] = np.linalg.norm(first-local[valid], axis=1) < 1e-5
            vis &= (depth > 0) & (rc >= 0).all(1) & (rc < v.shape).all(1)
            vis &= ~contains(robot, np.nan_to_num(rc, nan=-1e4))
            expected.append(rc[:, ::-1])
            visible.append(vis)
        expected, visible = np.array(expected), np.array(visible)
        known = np.asarray(known, bool)
        visible &= known[:,None]
        row = dict(id=clip['id'], frames=len(views), points=len(query), source_surface_hits=int(valid.sum()),
                   models={}, expected_xy=np.nan_to_num(expected, nan=-1).tolist(), visibility_proxy=visible.tolist(),
                   visibility_known_frames=known.tolist())
        for name, model in inference['models'].items():
            xy = np.asarray(model['xy']).reshape(len(views),len(query),2)
            reported = np.asarray(model['visible'],bool).reshape(len(views),len(query))
            errors = np.linalg.norm(xy-expected, axis=2)
            eligible = visible.copy()
            eligible[0] = False  # Query frame is given, not predicted.
            accepted = eligible & reported
            denominator = int(eligible.sum())
            row['models'][name] = dict(eligible_observations=denominator,
                reported_visible=int(accepted.sum()),
                correct_2px=int(np.sum(accepted & (errors <= 2))),
                correct_5px=int(np.sum(accepted & (errors <= 5))),
                median_error_px=float(np.median(errors[accepted])) if accepted.any() else None,
                p95_error_px=float(np.percentile(errors[accepted],95)) if accepted.any() else None,
                visible_against_occlusion_proxy=int(np.sum(reported[1:] & ~visible[1:] & valid & known[1:,None])),
                seconds=model['seconds'])
            end=accepted[-1]
            row['models'][name]['endpoint']=dict(eligible=int(eligible[-1].sum()),reported_visible=int(end.sum()),
                correct_2px=int(np.sum(end & (errors[-1]<=2))),correct_5px=int(np.sum(end & (errors[-1]<=5))),
                median_error_px=float(np.median(errors[-1,end])) if end.any() else None,
                p95_error_px=float(np.percentile(errors[-1,end],95)) if end.any() else None)
            anchors = np.asarray(inference.get('anchor_xyz_m',[])).reshape(-1,3)
            if len(anchors):
                row['models'][name]['rigid_geometry'] = rigid_error(anchors,xy,reported,views,local,rotations,positions)
                # Restrict reporting to archived sensor checkpoints without
                # using truth visibility to alter the model's point selection.
                checkpoints = [0, *np.flatnonzero(known & (np.arange(len(known)) > 0)).tolist()]
                row['models'][name]['known_frame_rigid_geometry'] = rigid_error(
                    anchors, xy[checkpoints], reported[checkpoints], [views[i] for i in checkpoints],
                    local, [rotations[i] for i in checkpoints], [positions[i] for i in checkpoints])
                if known[-1]:
                    row['models'][name]['endpoint_rigid_geometry'] = rigid_error(
                        anchors, xy[[0,-1]], reported[[0,-1]], [views[0],views[-1]],
                        local, [rotations[0],rotations[-1]], [positions[0],positions[-1]])
                # Evaluation-only substitutions diagnose which stage is wrong.
                # These are never predictions and never reach the policy.
                exact_anchors=local @ rotations[0].T + positions[0]
                row['models'][name]['diagnostic_exact_anchors_predicted_tracks'] = rigid_error(
                    exact_anchors,xy,reported,views,local,rotations,positions)
                if 'diagnostic_measured_anchors_exact_tracks' not in row:
                    row['diagnostic_measured_anchors_exact_tracks'] = rigid_error(
                        anchors,expected,visible,views,local,rotations,positions)
        result['clips'].append(row)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps([{c['id']:c['models']} for c in result['clips']],indent=2))


if __name__ == '__main__':
    main()
