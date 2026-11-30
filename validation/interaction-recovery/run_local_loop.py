"""Autonomous local instructions in official layouts; no scripted policy or coordinate seeds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

if os.environ.get("PYRUA_INTERACTION_SOURCE"):
    sys.path.insert(0, os.environ["PYRUA_INTERACTION_SOURCE"])

from run_official import REPO, prepare, read, run, write
from score_official import records

CASES = {
    'placement': ('stack_blocks', 46, 240, 'Pick up the wooden block with light grain texture, place it '
                  'on the purple block, withdraw, then reobserve and pick up that same wooden block again. '
                  'End after lifting it at least 5 cm clear of its support. Do not complete the full stacking task.'),
    'alignment0': ('insert_tubes', 0, 300, 'Select one white tube with an orange cap from the current image. '
                   'Pick it up, turn it upright, reobserve its actual tip and an empty opening, and insert '
                   'that same tube into the opening. Release and withdraw. Stop after this single tube.'),
    'alignment54': ('insert_tubes', 54, 300, 'Select one white tube with an orange cap from the current image. '
                    'Pick it up, turn it upright, reobserve its actual tip and an empty opening, and insert '
                    'that same tube into the opening. Release and withdraw. Stop after this single tube.'),
    'continuation': ('hang_mugs', 2, 240, 'Select the yellow mug from the current image and hang that one mug '
                     'on a free peg. Choose a stable grasp that leaves its handle opening free for the peg. '
                     'Use a new view when contact features are unclear; restage and regrasp if necessary. '
                     'Release, withdraw, and verify that this mug stays supported. Stop after this one mug.'),
}


def install_local_instruction():
    """Change only the public instruction before the real harness and agent initialize."""
    from dataclasses import replace
    from pyrualean.hosts import xpolicylab_robodojo_rgb as host

    original = host.dump_card

    def card(*args, **kwargs):
        result = original(*args, **kwargs)
        return replace(result, task_language=os.environ['PYRUA_LOCAL_INSTRUCTION'])

    host.dump_card = card


def summarize(folder):
    paths = list(folder.rglob('result.json'))
    if not paths:
        return {'status': 'missing_result', 'completed': False}
    episode = read(paths[0])
    root = paths[0].parent
    events_file = root / 'observation_phases/events.jsonl'
    events = records(events_file) if events_file.exists() else []
    events = [e['report'] for e in events if e.get('kind', e.get('type')) == 'interaction_loop']
    truth_file = root / 'bench/native-feedback-truth.jsonl'
    frames = records(truth_file) if truth_file.exists() else []
    prepared = next((e for e in reversed(events) if e['reason'] in
                     ('prepared', 'executor_instance_bound_before_grasp')), {})
    source = prepared.get('target_geometry', {}).get('center_xyz_m')
    selected = None
    if frames and source:
        import numpy as np
        selected = min((k for k in frames[0]['positions'] if k not in ('slot', 'cup_holder')),
                       key=lambda k: np.linalg.norm(np.subtract(frames[0]['positions'][k], source)))
    inserted = bool(selected and frames and all(frames[-1].get('seated', {}).get(selected, [False])))
    # Other relations require dedicated release/support scoring; never infer success from model finish.
    native = records(root / 'calls.jsonl') if (root / 'calls.jsonl').exists() else []
    # Associate public commands with native frames; include grip embedded in move_pose.
    cursor, commands = 0, []
    for row in native:
        used = row.get('env_steps') or 0
        if row.get('stateful') and used:
            k = row.get('kwargs', {})
            if row.get('tool') in ('move_pose', 'grip') and k.get('gripper') in (-1, 1):
                commands.append((cursor, cursor + used, k.get('arm'), k['gripper']))
            cursor += used
    from score_official import tcp
    released = False
    stable = False
    if selected and frames:
        latest = {arm: next((c for c in reversed(commands) if c[2] == arm), None) for arm in ('left', 'right')}
        open_arms = [a for a, c in latest.items() if c is not None and c[3] == -1 and
                     any(before[2] == a and before[3] == 1 and before[1] <= c[0] for before in commands)]
        released = bool(open_arms and all(
            np.linalg.norm(np.asarray(frames[-1]['positions'][selected]) - tcp(frames[-1], a)) >= .08
            for a in ('left', 'right')))
        tail = [f for f in frames if f['step'] >= frames[-1]['step'] - 8]
        stable = bool(len(tail) >= 9 and max(np.linalg.norm(np.subtract(f['positions'][selected],
                       tail[-1]['positions'][selected])) for f in tail) <= .004)
    inserted = inserted and released and stable
    hung = bool(selected and frames and released and stable and
                all(frames[-1].get('hung', {}).get(selected, [False])))
    regrasp = False
    details = {}
    if selected == 'block_2' and frames:
        import numpy as np
        # Independent, trajectory-based local scoring. These positions are never sent to the policy.
        support = np.asarray(frames[0]['positions']['block_0'])
        placed = []
        for frame in frames:
            point = np.asarray(frame['positions'][selected])
            delta = point - np.asarray(frame['positions']['block_0'])
            if np.linalg.norm(delta[:2]) <= .025 and .025 <= delta[2] <= .065:
                placed.append((frame['step'], point))
        if placed:
            last = np.asarray(frames[-1]['positions'][selected])
            regrasp = (last[2] - placed[-1][1][2] >= .050
                       and np.linalg.norm(np.asarray(frames[-1]['positions']['block_0']) - support) <= .005)
            # Require an actual open and a later close, not a carried object passing over the support.
            placed_steps = {step for step, _ in placed}
            release = next((c for c in commands if c[3] == -1 and c[0] in placed_steps), None)
            reclose = (next((c for c in commands if c[3] == 1 and c[0] > release[1]), None)
                       if release else None)
            withdrawn = bool(release and reclose and any(
                f['step'] > release[1] and f['step'] < reclose[0] and f['step'] in placed_steps and
                np.linalg.norm(tcp(f, release[2]) - f['positions'][selected]) >= .06 for f in frames))
            regrasp = bool(regrasp and withdrawn)
            details = {'placed_candidates': len(placed), 'final_lift_over_placement_mm':
                       float((last[2] - placed[-1][1][2]) * 1000)}
    return {'status': episode.get('status'), 'selected_offline': selected, 'completed': inserted or regrasp or hung,
            'completion_basis': 'official_single_instance_released_and_stable' if inserted or hung else
                                'release_then_same_target_regrasp' if regrasp else 'not_verified',
            'score_details': {**details, 'released_and_withdrawn': released, 'stable_last_8_steps': stable},
            'native_steps': max((f['step'] for f in frames), default=0),
            'policy_wall_s': episode.get('policy_wall_s'), 'total_wall_s': episode.get('total_wall_s'),
            'model_calls': max((e.get('model_calls', 0) for e in events), default=0),
            'branches': [e['reason'] for e in events],
            'blocked_actions': sum(bool(c.get('summary', {}).get('blocked')) for c in native),
            'reported_finish': episode.get('finish'), 'episode': str(root)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--case', choices=CASES, action='append')
    cli.add_argument('--repeats', type=int, default=3)
    cli.add_argument('--selection-scope', choices=('specific', 'any_matching'), default='specific',
                     help='Explicit goal constraint; use any_matching only when the local instruction permits choosing one instance')
    cli.add_argument('--perception-stage', choices=('shadow','geometry','views','servo','relations'),
                     help='Opt-in cumulative perception changes; omitted retains frozen baseline')
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error('--repeats must be positive')
    root = args.out.resolve()
    if root.exists():
        raise ValueError('Use a new output directory; preserve all previous attempts')
    root.mkdir(parents=True)
    config = read(Path(__file__).with_name('config-interaction-loop.json'))
    config['interaction_selection_scope'] = args.selection_scope
    config['openvl']['config'] = str(REPO/'source/integrations/migrations/openvl/capabilities_visual.yml')
    if args.perception_stage:
        config['perception_belief'] = {'stage':args.perception_stage,'max_records':128,'max_age_steps':8}
    hashes = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((REPO / 'source/src/pyrualean').rglob('*.py'))}
    import shutil
    shutil.copytree(REPO / 'source/src/pyrualean', root / 'source_snapshot/pyrualean',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(REPO / 'source/integrations', root / 'source_snapshot/integrations',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    os.environ['PYRUA_INTERACTION_SOURCE'] = str(root / 'source_snapshot')
    write(root / 'protocol.json', {'cases': args.case or list(CASES), 'repeats': args.repeats,
                                 'policy': 'original OpenVL + PoS runtime, live RGB only',
                                 'source_sha256': hashes, 'config': config, 'model': os.environ.get('PYRUALEAN_MODEL'),
                                 'max_turns': 36, 'max_views': 3, 'max_corrections': 3, 'max_restages': 1})
    summaries = []
    for case in args.case or CASES:
        task, layout, budget, instruction = CASES[case]
        for repeat in range(args.repeats):
            trial = root / f'{case}-{repeat}'
            trial.mkdir()
            write(trial / 'config-local.json', config)
            os.environ['PYRUA_LOCAL_INSTRUCTION'] = instruction
            run(task, layout, 'local', root=trial, prepare=prepare, budget_s=budget,
                entry=[str(Path(__file__).resolve()), '--policy'])
            summaries.append({'case': case, 'layout': layout, 'repeat': repeat, **summarize(trial)})
            write(root / 'summary.json', summaries)
            print(json.dumps(summaries[-1]), flush=True)
            if (root / 'STOP').exists():
                print('Stopped at requested trial boundary', flush=True)
                return
            if summaries[-1]['status'] in ('boot_error', 'missing_result'):
                raise RuntimeError('Infrastructure failure; preserve evidence and stop this batch')


if __name__ == '__main__':
    if '--policy' in sys.argv:
        sys.argv.remove('--policy')
        install_local_instruction()
        from pyrualean import play
        raise SystemExit(play.main())
    main()
