"""Six bounded grasp-only probes, three shapes and two evaluation seeds.

Instructions name objects; all poses and actions are produced by the normal
policy. Evaluator labels are consumed only by post-exit scoring.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from paired import ROOT, now, read, write
from gpu_run import inventory, idle


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--budget-s', type=int)
    p.add_argument('--source', type=Path)
    p.add_argument('--baseline-root', type=Path, help='Use its frozen policy and pin its auxiliary settings')
    a = p.parse_args()
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=a.resume)
    lock = (root/'supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    frozen = root/'frozen-source'
    if not a.resume:
        source = a.source or (a.baseline_root/'frozen-source' if a.baseline_root else ROOT/'source')
        shutil.copytree(source, frozen, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    labels = {'wood': 'block_2', 'tape': 'target', 'tube': 'selected'}
    cases = {}
    for name, task, layout, query in [('wood','stack_blocks',46,'the wooden block with light grain texture'),
        ('tape','general_pickup',48,'the gray tape dispenser'),
        ('tube','insert_tubes',0,'one white tube with an orange cap')]:
        instruction = (f'From current RGB, select {query}. Locate it and choose a feasible grasp. '
            'Use one explicit set_gripper(CLOSE) at contact, then lift the selected object about 6 cm '
            'without changing XY or orientation. Observe whether that same object follows the gripper, '
            'report the result and finish. This task ends after this one grasp and short lift; '
            'do not place, insert, release, or attempt another grasp.')
        cases[name] = [task, layout, 300, instruction]
    if a.resume:
        protocol = read(root/'protocol.json')
        if a.budget_s is not None and a.budget_s != protocol['policy_budget_s']:
            raise ValueError('Cannot change the budget of a resumed experiment')
        cases = read(root/'cases.json')
    else:
        protocol = dict(created=now(), scope=__doc__, cases=cases, eval_seeds=[0,1],
            model_seeds=[1700,1701], policy_budget_s=a.budget_s or 300, total=6,
            baseline_root=str(a.baseline_root.resolve()) if a.baseline_root else None,
            caveat='Small diagnostic sample, not an estimate of general grasp reliability.')
        write(root/'cases.json', cases)
        write(root/'protocol.json', protocol)
        if a.baseline_root:
            first = read(a.baseline_root/'summary.json')['episodes'][0]
            options = read(Path(first['episode'])/'result.json')['generation']['options']
            write(root/'runtime-budgets.json', {k: options[k] for k in
                ('auxiliary_budget_s','auxiliary_round_budget_s','auxiliary_stage_budget_s','planner_reserve_s')})
    rows = read(root/'summary.json')['episodes'] if (root/'summary.json').exists() else []
    completed = {(r['case'],r['eval_seed']) for r in rows if r['valid_episode']}
    auth = read(ROOT/'outputs/authorization.json')['released_uuids']
    for seed in (0,1):
        for case in cases:
            if (case,seed) in completed:
                continue
            waiting = time.monotonic()
            while True:
                if (root/'STOP').exists():
                    write(root/'status.json', dict(state='stopped', finished=len(rows), total=6)); return
                xml = subprocess.check_output(['nvidia-smi','-q','-x'], text=True)
                gpus = inventory(xml, lambda pid: Path(f'/proc/{pid}').stat().st_uid)
                if any(g['uuid'] in auth and idle(g,os.getuid()) for g in gpus):
                    break
                write(root/'status.json', dict(state='waiting_for_gpu', time=now(), case=case,
                    eval_seed=seed, finished=len(rows), total=6))
                if time.monotonic()-waiting > 3600:
                    raise TimeoutError('No authorized idle GPU for one hour')
                time.sleep(30)
            dest = root/f'{case}-s{seed}'
            if dest.exists():
                # Retain failed infrastructure launches; never overwrite their records.
                archive = root/'infrastructure'
                archive.mkdir(exist_ok=True)
                dest.rename(archive/f'{dest.name}-{time.time_ns()}')
            write(root/'status.json', dict(state='running', time=now(), pid=os.getpid(),
                case=case, eval_seed=seed, finished=len(rows), total=6, episode=str(dest)))
            cmd = ['bash',str(ROOT/'validation/perception-loop/launch_compare.sh'),
                str(dest.relative_to(ROOT/'outputs')), '--local-sam', '--mode','simple',
                '--prior-source',str(frozen), '--current-source',str(frozen),
                '--case',case, '--cases-json',str(root/'cases.json'), '--eval-seed',str(seed),
                '--budget-s',str(protocol['policy_budget_s']), '--wait-gpu-s','3600',
                '--grasp-target-label',labels[case], '--comparison','Grasp-only diagnostic; frozen current implementation.']
            if (root/'runtime-budgets.json').exists():
                cmd += ['--runtime-budgets',str(root/'runtime-budgets.json')]
            code = subprocess.call(cmd, cwd=ROOT)
            if code:
                write(root/'status.json', dict(state='failed', case=case, eval_seed=seed,
                    exit_code=code, finished=len(rows), total=6)); return code
            rows.extend(read(dest/'summary.json')['episodes'])
            if protocol.get('baseline_root'):
                baseline = Path(protocol['baseline_root'])/dest.name/'protocol.json'
                if baseline.exists():
                    expected = read(baseline)['source_sha256']['simple']
                    assert read(dest/'protocol.json')['source_sha256']['simple'] == expected, 'Policy source drift'
            write(root/'summary.json', dict(updated=now(), expected=6, episodes=rows,
                grasp_successes=sum(r['completed'] for r in rows),
                correct_confirmations=sum(r.get('grasp_correctly_confirmed',False) for r in rows),
                confirmed_and_stopped=sum(r['correctly_confirmed_and_stopped'] for r in rows)))
    write(root/'status.json', dict(state='complete', time=now(), finished=len(rows), total=6))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
