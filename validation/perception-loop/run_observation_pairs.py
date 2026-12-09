"""Frozen paired grasp experiment; GPU leases and per-episode summaries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from paired import ROOT, now, read, write
from gpu_run import inventory, idle, acquire
from audit_executed_observation import inspect


def hashes(source):
    return {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.rglob('*.py'))}


def build_summary(root, expected, diagnostics=None):
    """Rebuild only derived metrics; missing movement is unknown, not an exception."""
    diagnostics = {} if diagnostics is None else diagnostics
    rows = []
    for path in sorted((root/'pairs').glob('*/*/*/scored.json')):
        row = read(path)
        episode = str(path.parent)
        if episode not in diagnostics:
            diagnostics[episode] = inspect(path.parent)
        audit = diagnostics[episode]
        row['execution_audit'] = dict(
            runtime_observation_calls=len(audit['runtime_observation_calls']),
            runtime_observation_moves=sum(r.get('moved') is True for r in audit['observation_reports']),
            runtime_observation_unknown=sum(r.get('moved') is None for r in audit['observation_reports']),
            completion_rechecks=audit['completion_rechecks'],
            completion_statuses=audit['completion_statuses'], api_wait_s=audit['api_wait_s'])
        rows.append(row)
    modes = {}
    for mode in ('prior','simple'):
        finished = [r for r in rows if r['mode']==mode]
        group = [r for r in finished if r.get('valid_perception_comparison',r['valid_episode'])]
        modes[mode] = dict(finished=len(finished), valid=len(group),
            raw_grasp_successes=sum(r['completed'] for r in finished),
            grasp_successes=sum(r['completed'] for r in group),
            correct_confirmations=sum(r.get('grasp_correctly_confirmed',False) for r in group),
            physically_verified_finishes=sum(r['physically_verified_finish'] for r in group),
            zero_extra_steps_stops=sum(r['correctly_confirmed_and_stopped'] for r in group),
            useful_observation_moves=sum(r['observation_effects']['useful_moved_operations'] for r in group),
            unproductive_observation_moves=sum(r['observation_effects']['unproductive_moved_operations'] for r in group),
            observation_steps=sum(r['observation_effects']['physical_steps'] for r in group),
            completion_rechecks=sum(r['execution_audit']['completion_rechecks'] for r in group))
    return dict(updated=now(),expected=expected,episodes=rows,by_version=modes), list(diagnostics.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--prior-source', required=True, type=Path)
    parser.add_argument('--current-source', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--authorization', type=Path, default=ROOT/'outputs/authorization.json')
    parser.add_argument('--perception-overrides', type=Path)
    parser.add_argument('--target-labels', type=Path, help='Offline labels by case and evaluation seed')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0,1], help='Evaluation seeds; model seed is 1700 + evaluation seed')
    parser.add_argument('--comparison', default='Paired perception implementation comparison; SAM3 and DINOv2 retained.')
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source_hashes = {}
    for mode, source in [('prior', args.prior_source), ('simple', args.current_source)]:
        dest = root / 'frozen' / mode / 'source'
        shutil.copytree(source, dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        source_hashes[mode] = hashes(dest)
    for name, source in [('cases.json', 'outputs/grasp-probes-r2/cases.json'),
                         ('runtime-budgets.json', 'outputs/grasp-budget-600/runtime-budgets.json'),
                         ('authorization.json', args.authorization)]:
        shutil.copy2(ROOT / source, root / name)
    labels = (read(args.target_labels) if args.target_labels else
              {'wood': {'0':'block_2','1':'block_2'}, 'tape': {'0':'target','1':'target'},
               'tube': {'0':'selected','1':'selected'}})
    if args.perception_overrides:
        shutil.copy2(args.perception_overrides, root/'perception-overrides.json')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Evaluation seeds must be distinct')
    jobs = [dict(case=case, seed=seed, first='prior' if (index+seed) % 2 == 0 else 'simple')
            for seed in args.seeds for index, case in enumerate(labels)]
    expected = 2 * len(jobs)
    protocol = dict(created=now(), pairs=jobs, expected_episodes=expected, workers=args.workers,
        prior_source=str(args.prior_source), current_source=str(args.current_source),
        source_sha256=source_hashes, cases=read(root/'cases.json'), evaluator_labels=labels,
        budget_s=300, max_turns=36, model='qwen3.8-flash', model_seeds=[1700+s for s in args.seeds],
        runtime_budgets=read(root/'runtime-budgets.json'),
        comparison=args.comparison,
        perception_overrides=read(args.perception_overrides) if args.perception_overrides else {},
        scheduling=f'Up to {args.workers} concurrent pairs; each pair keeps one physical GPU for its sequential versions. '
                   'Version order reverses across seeds. Every policy launch rechecks process ownership.',
        metrics='Geometry coverage, measured observation gain, grasp correctness, physically verified success finish, '
                'and legacy zero-physical-steps-after-confirmation stop criterion reported separately.',
        limitations='These pairs are diagnostic; API seed is best effort. Concurrent lanes share model service. '
                    'No success-rate generalization; evaluation truth enters only post-exit scoring.',
        runner_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),
            ROOT/'validation/perception-loop/compare_versions.py',ROOT/'validation/perception-loop/paired.py']})
    write(root/'protocol.json', protocol)
    auth = read(root/'authorization.json')
    lock = threading.Lock()
    reserved, active, failures, diagnostics = set(), {}, {}, {}

    def snapshot(state='running'):
        with lock:
            report, audit = build_summary(root, expected, diagnostics)
            rows = report['episodes']
            write(root/'summary.json', report)
            write(root/'audit.json', audit)
            write(root/'status.json', dict(state=state,time=now(),pid=os.getpid(),
                  finished=len(rows),expected=expected,running=active,failures=failures))
            return len(rows)

    def run_pair(job):
        key=f"{job['case']}-s{job['seed']}"
        gpu,lease=None,None
        try:
            deadline=time.monotonic()+3600
            while gpu is None:
                if (root/'STOP').exists():return
                xml=subprocess.check_output(['nvidia-smi','-q','-x'],text=True)
                candidates=inventory(xml,lambda pid:Path(f'/proc/{pid}').stat().st_uid)
                with lock:
                    free=[g['uuid'] for g in candidates if g['uuid'] in auth['released_uuids']
                          and g['uuid'] not in reserved and idle(g,os.getuid())]
                    for candidate in free:
                        lease=acquire(candidate)
                        if lease is not None:
                            gpu=candidate;reserved.add(gpu)
                            break
                    active[key]=dict(state='launching' if gpu else 'waiting_for_gpu',gpu=gpu,first=job['first'])
                if gpu is None:
                    if time.monotonic()>=deadline:raise TimeoutError('No authorized idle GPU for one hour')
                    time.sleep(30)
            admission=root/'pair-authorizations'/f'{key}.json'
            write(admission,{**auth,'released_uuids':[gpu]})
            destination=root/'pairs'/key
            cmd=['bash',str(ROOT/'validation/perception-loop/launch_compare.sh'),
                str(destination.relative_to(ROOT/'outputs')),'--local-sam',
                '--prior-source',str(root/'frozen/prior/source'),
                '--current-source',str(root/'frozen/simple/source'),
                '--case',job['case'],'--cases-json',str(root/'cases.json'),
                '--eval-seed',str(job['seed']),'--first-mode',job['first'],
                '--budget-s','300','--wait-gpu-s','3600',
                '--runtime-budgets',str(root/'runtime-budgets.json'),
                '--grasp-target-label',labels[job['case']][str(job['seed'])],
                '--authorization',str(admission),'--comparison',protocol['comparison']]
            if args.perception_overrides:
                cmd.extend(['--perception-overrides',str(root/'perception-overrides.json')])
            (root/'logs').mkdir(exist_ok=True)
            with (root/'logs'/f'{key}.log').open('w') as log:
                env=dict(os.environ,PYRUA_GPU_LEASE_FD=str(lease.fileno()),PYRUA_GPU_LEASE_UUID=gpu)
                proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    env=env,pass_fds=(lease.fileno(),))
                with lock:active[key].update(state='running',pid=proc.pid)
                code=proc.wait()
            if code:raise RuntimeError(f'Pair process exited {code}; see logs/{key}.log')
        except Exception as exc:
            with lock:failures[key]=f'{type(exc).__name__}: {exc}'
        finally:
            if lease is not None:lease.close()
            with lock:
                active.pop(key,None)
                if gpu:reserved.discard(gpu)

    snapshot('starting')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run_pair,job) for job in jobs]
        while any(not future.done() for future in futures):
            snapshot()
            time.sleep(15)
        for future in futures:future.result()
    count=snapshot()
    snapshot('stopped' if (root/'STOP').exists() else 'complete' if count==expected and not failures else 'failed')
    return int(bool(failures))


if __name__=='__main__':
    raise SystemExit(main())
