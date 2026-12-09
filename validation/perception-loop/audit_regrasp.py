"""Offline regrasp audit v2: anchor lift height before reclose, not during ascent.

Does not modify frozen policies or their original score files. Reads evaluator
truth only after an episode's result.json and calls.jsonl have been written.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pyrualean.hosts import robodojo_kinematics as kin


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def grip_transitions(calls):
    cursor, last, changes = 0, {}, []
    for call in calls:
        used = call.get('env_steps') or 0
        if not call.get('stateful') or not used:
            continue
        kwargs = call.get('kwargs', {})
        arm, grip = kwargs.get('arm'), kwargs.get('gripper')
        if call.get('tool') in ('move_pose', 'grip') and arm in ('left', 'right') and grip in (-1, 1):
            if last.get(arm) != grip:
                changes.append(dict(start=cursor, end=cursor+used, arm=arm, grip=grip, previous=last.get(arm)))
            last[arm] = grip
        cursor += used
    return changes


def evaluate(frames, calls, *, tcp=None):
    tcp = tcp or (lambda f, arm: kin.tcp(kin.fk(arm, f['joints'][arm])))
    if not frames:
        return dict(completed=None, reason='missing_truth')
    frames = {f['step']: f for f in frames}
    first, final = frames[min(frames)], frames[max(frames)]
    target, support = 'block_2', 'block_0'  # same requested fixture roles as the original scorer
    def supported(f):
        delta = np.subtract(f['positions'][target], f['positions'][support])
        return np.linalg.norm(delta[:2]) <= .025 and .025 <= delta[2] <= .065
    changes = grip_transitions(calls)
    cycles = []
    for release in changes:
        if release['grip'] != -1 or release['previous'] != 1:
            continue
        close = next((c for c in changes if c['arm'] == release['arm'] and
                      c['grip'] == 1 and c['start'] > release['end']), None)
        if close is None or close['start'] not in frames or release['start'] not in frames:
            continue
        # Restrict placement/withdrawal evidence to the open-gripper interval.
        resting = [f for step, f in frames.items() if release['end'] < step < close['start'] and supported(f)]
        withdrawn = [f for f in resting if np.linalg.norm(np.subtract(tcp(f, release['arm']),
                                                           f['positions'][target])) >= .06]
        before = frames[close['start']]
        lift = float(final['positions'][target][2]-before['positions'][target][2])
        # Preserve the original 5-mm final support-displacement condition.
        support_motion = float(np.linalg.norm(np.subtract(final['positions'][support], first['positions'][support])))
        complete = bool(supported(frames[release['start']]) and supported(before) and
                        withdrawn and lift >= .050 and support_motion <= .005)
        cycles.append(dict(release_start=release['start'], release_end=release['end'],
            reclose_start=close['start'], reclose_end=close['end'], arm=release['arm'],
            withdrawn_steps=[f['step'] for f in withdrawn],
            reference_target_z_m=before['positions'][target][2], final_target_z_m=final['positions'][target][2],
            lift_mm=1000*lift, support_final_displacement_mm=1000*support_motion, completed=complete))
    return dict(completed=any(c['completed'] for c in cycles), cycles=cycles,
                reason='scored_release_withdraw_reclose' if cycles else 'no_release_withdraw_reclose_cycle')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    a = p.parse_args()
    rows = []
    for result in sorted(a.root.glob('placement-s*/*/result.json')):
        episode = result.parent
        calls = episode/'calls.jsonl'
        truth = episode/'bench/native-feedback-truth.jsonl'
        if not calls.exists() or not truth.exists():
            continue
        original = json.loads((episode/'scored.json').read_text()) if (episode/'scored.json').exists() else {}
        audited = evaluate(records(truth), records(calls))
        events = records(episode/'observation_phases/events.jsonl')
        terminal = [e['native_step'] for e in events if e.get('type') == 'paired_terminal']
        steps = max(f['step'] for f in records(truth))
        finish = json.loads(result.read_text()).get('finish') or {}
        after_stop = steps-min(terminal) if terminal else None
        rows.append(dict(episode=str(episode), original_completed=original.get('completed'), **audited,
            steps_after_terminal=after_stop, reported_success=finish.get('status') == 'success',
            correctly_confirmed_and_stopped=bool(audited['completed'] and finish.get('status') == 'success' and after_stop == 0)))
    report = dict(audit='v2', correction='Lift baseline is the supported target immediately BEFORE reclose. '
                  'The old broad placed-height window also included frames during ascent, underestimating lift.',
                  scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), episodes=rows)
    path = a.root/'regrasp-audit-v2.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
