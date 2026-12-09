"""Post-exit grasp audit v2: anchor at settled closure, then check retention.

The previous evaluator anchored rigid motion before finger closure. A freely
rotating object can settle into a valid grasp during closure. This audit keeps
its lift/distance thresholds, changes the anchor to postclosure, and separately
checks all subsequent held frames. Original scored.json files are never changed.
Object root distances are used for rigid motion only, not visual-center accuracy.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def hand_pose(frame, arm):
    from pyrualean.hosts import robodojo_kinematics as kin
    flange = kin.fk(arm, frame['joints'][arm])
    return kin.tcp(flange), flange[:3, :3]


def audit(calls, frames, target, pose=hand_pose):
    used, close, lift, release = 0, None, None, None
    for row in calls:
        before, used = used, used + (row.get('env_steps') or 0)
        tool, args = row['tool'], row.get('kwargs', {})
        if used <= before:
            continue
        if close is None and tool == 'grip' and args.get('gripper') == 1:
            close = (args['arm'], before, used)
            continue
        if close and tool in ('move_pose', 'grip') and args.get('arm') == close[0]:
            if args.get('gripper') == -1:
                release = before
                break
            if lift is None and tool == 'move_pose':
                lift = used
    result = dict(version='postclosure-v2', target=target, closed=close is not None,
                  lift_executed=lift is not None, lift_success=False, sustained_success=False)
    if close is None or lift is None:
        return {**result, 'reason': 'no_explicit_close_or_lift'}
    arm, preclose, postclose = close
    result.update(arm=arm, preclose_step=preclose, postclose_step=postclose,
                  postlift_step=lift, release_step=release)
    if postclose not in frames or lift not in frames or target is None:
        return {**result, 'reason': 'missing_truth_or_target', 'scorable': False}
    first, last = frames[postclose], frames[lift]
    p0, r0 = pose(first, arm)
    p1, r1 = pose(last, arm)
    motion, carried = {}, []
    for label, xyz in first['positions'].items():
        start, end = np.asarray(xyz), np.asarray(last['positions'][label])
        rise = float(end[2] - start[2])
        drift = float(np.linalg.norm(end - (p1 + (r1 @ r0.T) @ (start-p0))))
        motion[label] = dict(rise_mm=1000*rise, rigid_drift_mm=1000*drift)
        if p1[2]-p0[2] >= .030 and rise >= .025 and drift <= .025 and np.linalg.norm(start-p0) <= .11:
            carried.append(label)
    lift_success = carried == [target]
    held = [frame for step, frame in sorted(frames.items())
            if step >= lift and (release is None or step <= release)]
    drifts = []
    for frame in held:
        p, r = pose(frame, arm)
        predicted = p + (r @ r0.T) @ (np.asarray(first['positions'][target])-p0)
        drifts.append(float(1000*np.linalg.norm(np.asarray(frame['positions'][target])-predicted)))
    # Do not erase a slip/drop because a later frame happens to return nearby.
    maximum = max(drifts) if drifts else None
    retained = lift_success and maximum is not None and maximum <= 25
    return {**result, 'scorable': True, 'carried': carried, 'motion': motion,
            'lift_mm': float(1000*(p1[2]-p0[2])), 'lift_success': lift_success,
            'retained_during_held_interval': retained,
            'sustained_success': retained and release is None,
            'checked_held_frames': len(held), 'last_checked_step': held[-1]['step'] if held else None,
            'max_postlift_rigid_drift_mm': maximum,
            'reason': 'ok' if retained else 'lift_or_retention_failed'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = dict(scope=__doc__, thresholds=dict(tcp_lift_mm=30, object_rise_mm=25,
                 rigid_drift_mm=25, initial_root_distance_mm=110), episodes=[], by_mode={})
    for score_path in sorted(args.run.rglob('scored.json')):
        folder = score_path.parent
        if not (folder/'result.json').is_file():
            raise ValueError('Only audit exited policies')
        scored = json.loads(score_path.read_text())
        frames = {frame['step']: frame for frame in rows(folder/'bench/native-feedback-truth.jsonl')}
        value = audit(rows(folder/'calls.jsonl'), frames, scored.get('selected_offline'))
        value.update(episode=str(folder), case=scored['case'], seed=scored['eval_seed'],
                     mode=scored['mode'], original_grasp_success=scored.get('grasp_probe', {}).get('grasp_success'))
        report['episodes'].append(value)
    for mode in sorted({e['mode'] for e in report['episodes']}):
        group = [e for e in report['episodes'] if e['mode'] == mode]
        report['by_mode'][mode] = dict(episodes=len(group),
            lift_successes=sum(e['lift_success'] for e in group),
            sustained_successes=sum(e['sustained_success'] for e in group))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['by_mode']))


if __name__ == '__main__':
    main()
