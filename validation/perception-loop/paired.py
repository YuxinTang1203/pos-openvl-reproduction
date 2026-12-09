"""Bounded, detached paired RoboDojo runs with identical policy instrumentation.

Evaluator truth is written by the isolated simulator and read only after the
policy exits. It is never read by --policy or included in model observations.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from functools import wraps

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'validation'/p) for p in
                ('interaction-recovery', 'failure-replay', 'pretrained-transfer', 'transfer-study')]


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str)+'\n')
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def records(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def quality(packet):
    if packet.get('status') != 'observed':
        return 0, 2.
    valid = [packet.get(role, {}) for role in ('source', 'destination')
             if packet.get(role, {}).get('status') == 'ok']
    uncertainty = 2-len(valid)+sum(min(1., f.get('sigma_m', .008)/.02) for f in valid)
    return len(valid), uncertainty


def view_assessment(before, after, identity_before, identity_after):
    n0, u0 = quality(before)
    n1, u1 = quality(after)
    useful = n1 > n0 or u0-u1 > .02 or (identity_before != 'confirmed' and identity_after == 'confirmed')
    return dict(useful=useful, observed_gain=u0-u1, features_before=n0, features_after=n1)


def record_measurement(measure):
    @wraps(measure)
    def measured(self, state, *args, **kwargs):
        packet = measure(self, state, *args, **kwargs)
        self.loop.recovery.phases.event('paired_measurement', reference=state.reference,
            native_step=self.primitives.env.get_status()['step'], packet=packet)
        return packet
    return measured


def policy():
    seed = int(os.environ['PYRUA_PAIR_SEED'])
    random.seed(seed)
    import numpy as np
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    if os.environ.get('PYRUA_RUNTIME_BUDGETS'):
        from pyrualean import openai_runtime
        options = json.loads(os.environ['PYRUA_RUNTIME_BUDGETS'])
        allowed = {'auxiliary_budget_s', 'auxiliary_round_budget_s', 'auxiliary_stage_budget_s', 'planner_reserve_s'}
        if set(options)-allowed:
            raise ValueError('Unknown validation budget override')
        original_agent = openai_runtime.run_openai_agent
        def fixed_budgets(*args, **kwargs):
            return original_agent(*args, **{**kwargs, **options})
        openai_runtime.run_openai_agent = fixed_budgets
    # Seed auxiliary streaming requests too; provider reproducibility is best effort.
    from pyrualean import openai_stream
    original_transport = openai_stream.streaming_transport
    def transport(*args, **kwargs):
        post = original_transport(*args, **kwargs)
        return lambda url, body, timeout_s: post(url, {**body, 'seed': seed, 'temperature': 0.}, timeout_s)
    openai_stream.streaming_transport = transport
    from run_local_loop import install_local_instruction
    install_local_instruction()
    from pyrualean.interaction_observation import FeatureObserver
    from pyrualean.interaction_loop import InteractionLoop
    FeatureObserver.measure = record_measurement(FeatureObserver.measure)
    reobserve = InteractionLoop.reobserve
    def observed(self, *args, **kwargs):
        state = self.current
        start = self.observer.primitives.env.get_status()['step']
        before, identity = copy.deepcopy(state.measurements), state.identity
        moved, error = False, None
        try:
            moved = reobserve(self, *args, **kwargs)
            return moved
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            end = self.observer.primitives.env.get_status()['step']
            after = copy.deepcopy(state.measurements)
            self.recovery.phases.event('paired_view', reference=state.reference,
                before_step=start, after_step=end, moved=bool(moved), error=error,
                before=before, after=after, identity_before=identity, identity_after=state.identity,
                assessment=view_assessment(before, after, identity, state.identity))
    InteractionLoop.reobserve = observed
    publish = InteractionLoop.publish
    def published(self, reason, **extra):
        report = publish(self, reason, **extra)
        if reason == 'local_goal_confirmed_stop_physical_actions_and_finish_success':
            self.recovery.phases.event('paired_terminal',
                native_step=self.observer.primitives.env.get_status()['step'], report=report)
        return report
    InteractionLoop.publish = published
    from pyrualean import play
    return play.main()


def cleanup_owned(token):
    """Only processes launched with this exact episode/service marker and UID."""
    marker = ('PYRUA_PAIRED_OWNER='+token).encode()+b'\0'
    def targets():
        found = []
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                if proc.stat().st_uid == os.getuid() and marker in (proc/'environ').read_bytes():
                    found.append(int(proc.name))
            except (OSError, ProcessLookupError):
                pass
        return found
    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = targets()
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if pids and sig == signal.SIGTERM:
            time.sleep(2)


def prepare_trial(dest, source):
    from record_feedback_truth import prepare
    prepare(dest, source)
    scripts = dest/'bench/scripts'
    shutil.copytree(source/'scripts', scripts, ignore=shutil.ignore_patterns('__pycache__'))
    path = scripts/'eval_policy.sh'
    text = path.read_text()
    old = 'export CUDA_VISIBLE_DEVICES="${device_id}"'
    assert text.count(old) == 1, 'Unexpected evaluator GPU binding script'
    # Keep the admitted physical UUID while the simulator uses logical cuda:0.
    path.write_text(text.replace(old, 'export CUDA_VISIBLE_DEVICES="${PYRUA_ADMITTED_GPU_UUID:?missing GPU admission}"'))


def summarize_trial(dest):
    from run_local_loop import summarize
    from score_official import score
    result = summarize(dest)
    result['identity_scoring'] = score(dest)
    events = records(dest/'observation_phases/events.jsonl')
    seen, observations = set(), []
    for event in events:
        if event.get('type') != 'paired_measurement':
            continue
        packet = event['packet']
        key = (event['reference'], packet.get('evidence_id', packet.get('step')))
        if key in seen or packet.get('step') != event['native_step']:
            continue
        seen.add(key)
        observations.append(quality(packet)[0])
    views = [e for e in events if e.get('type') == 'paired_view']
    moved = [e for e in views if e['after_step'] > e['before_step']]
    useful = [e for e in moved if e['moved'] and e['assessment']['useful']]
    terminal = [e['native_step'] for e in events if e.get('type') == 'paired_terminal']
    steps_after = result.get('native_steps', 0)-min(terminal) if terminal else None
    verified_finish = bool(result['completed'] and (result.get('reported_finish') or {}).get('status') == 'success')
    result.update(observation_packets=len(observations), effective_observation_packets=sum(n > 0 for n in observations),
                  observed_feature_count=sum(observations), view_attempts=len(views),
                  wrist_observation_moves=len(moved), useful_wrist_moves=len(useful),
                  ineffective_wrist_moves=len(moved)-len(useful),
                  physical_steps_after_terminal=steps_after,
                  physically_verified_finish=verified_finish,
                  correctly_confirmed_and_stopped=(None if verified_finish and steps_after is None
                                                   else bool(verified_finish and steps_after == 0)))
    return result


def aggregate(root, rows):
    fields = ('effective_observation_packets', 'observed_feature_count', 'ineffective_wrist_moves',
              'useful_wrist_moves', 'native_steps', 'completed', 'correctly_confirmed_and_stopped')
    pairs = []
    for key in sorted({(r['case'], r['eval_seed']) for r in rows}):
        pair = {r['mode']: r for r in rows if (r['case'], r['eval_seed']) == key}
        if set(pair) == {'baseline', 'migrated'} and all(r.get('valid_episode') for r in pair.values()):
            a, b = pair['baseline'], pair['migrated']
            pairs.append(dict(case=key[0], eval_seed=key[1],
                              migrated_minus_baseline={f: (None if a.get(f) is None or b.get(f) is None
                                                          else int(b[f])-int(a[f])) for f in fields}))
    write(root/'summary.json', dict(updated=now(), expected_episodes=12, episodes=rows,
                                    completed_pairs=len(pairs), pairs=pairs))


def admit(root, uuid, record, command, env, log):
    from gpu_run import inherited_lease_fd
    fd=inherited_lease_fd(uuid,env)
    return subprocess.Popen([sys.executable, str(ROOT/'validation/transfer-study/gpu_run.py'),
        '--uuid', uuid, '--authorization', str(root/'authorization.json'), '--record', str(record), '--', *command],
        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        pass_fds=() if fd is None else (fd,))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--sam-gpu', required=True)
    p.add_argument('--sam-port', type=int, default=47931)
    p.add_argument('--authorization', type=Path, required=True)
    args = p.parse_args()
    def interrupted(*_):
        raise KeyboardInterrupt('Supervisor terminated')
    signal.signal(signal.SIGTERM, interrupted)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.authorization, root/'authorization.json')
    frozen = root/'frozen/source'
    shutil.copytree(ROOT/'source', frozen, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    from run_local_loop import CASES
    cases = {name: CASES[name] for name in ('placement', 'alignment0', 'alignment54')}
    source_hashes = {str(f.relative_to(frozen)): hashlib.sha256(f.read_bytes()).hexdigest()
                     for f in sorted(frozen.rglob('*.py'))}
    baseline = read(ROOT/'configs/runtime-resolved-perception-loop.json')
    baseline['openvl']['config'] = str(frozen/'integrations/migrations/openvl/capabilities_visual.yml')
    baseline['part_dinov2_assets'] = str(args.assets.resolve())
    baseline['active_perception'] = dict(memory=False, view_selection=False, max_age_steps=64)
    from pyrualean.ablation_v17 import validate_options
    for mode in ('baseline', 'migrated'):
        config = copy.deepcopy(baseline)
        if mode == 'migrated':
            config['active_perception'].update(memory=True, view_selection=True)
        validate_options(config)
        write(root/f'config-{mode}.json', config)
    protocol = dict(created=now(), cases=cases, eval_seeds=[0, 1], request_seeds=[1700, 1701],
        model=os.environ['PYRUALEAN_MODEL'], budget_s=300, max_turns=36, max_views=3, max_corrections=3,
        max_restages=1, source_sha256=source_hashes, python=sys.executable,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline='Same DINO, binding/cache fixes, recovery and outcome verifier; memory and view selection disabled.',
        isolation='Official evaluator truth is scored only after policy exit.',
        note='eval_seed selects an official layout set; paired arms share layout index and eval_seed. Model seed is best effort.',
        metric_scope='effective observation = current deduplicated feature packet with >=1 accepted geometric feature, not truth accuracy; wrist metrics cover InteractionLoop.reobserve.',
        budget_note='300 s policy wall budget; 36 turns; existing native action budget. Outer watchdog 900 s includes boot and cleanup.')
    gpu_rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
    gpu_indices = {uuid.strip(): int(index) for index, uuid in (line.split(',') for line in gpu_rows.splitlines())}
    render_index = gpu_indices[args.gpu]
    protocol['gpu'] = dict(policy_sim_uuid=args.gpu, render_physical_index=render_index, sam_uuid=args.sam_gpu)
    write(root/'protocol.json', protocol)
    base_env = dict(os.environ, PYTHONPATH=str(frozen/'src')+os.pathsep+os.environ.get('PYTHONPATH', ''),
                    PYRUA_INTERACTION_SOURCE=str(frozen/'src'),
                    PYRUALEAN_SAM3_URL=f'http://127.0.0.1:{args.sam_port}',
                    ROBODOJO_MAX_BASH_RETRIES='1', OMNI_KIT_ACCEPT_EULA='YES',
                    ROBODOJO_FATAL_RESTART_COUNT='3', PYTHONDONTWRITEBYTECODE='1',
                    ROBODOJO_KIT_ARGS=f'--/renderer/activeGpu={render_index} --/renderer/multiGpu/enabled=false --/physics/cudaDevice=0')
    sam_token = str(root)+':sam'
    sam_env = dict(base_env, PYRUA_PAIRED_OWNER=sam_token, PYRUA_ADMITTED_GPU_UUID=args.sam_gpu)
    rows = []
    try:
        write(root/'status.json', dict(state='starting_sam', time=now(), pid=os.getpid()))
        with (root/'sam.log').open('w') as log:
            sam = admit(root, args.sam_gpu, root/'sam-admission.json',
                [sys.executable, '-u', '-m', 'pyrualean.hosts.sam3_service', '--gpu', '0', '--port', str(args.sam_port),
                 '--audit', str(root/'sam-requests.jsonl')], sam_env, log)
            for _ in range(180):
                if sam.poll() is not None:
                    raise RuntimeError('SAM service failed; inspect sam.log')
                try:
                    with urllib.request.urlopen(base_env['PYRUALEAN_SAM3_URL']+'/health', timeout=1) as response:
                        if response.status == 200:
                            break
                except Exception:
                    time.sleep(1)
            else:
                raise TimeoutError('SAM readiness timeout')
            for index, (case, (task, layout, _, instruction)) in enumerate(cases.items()):
                for eval_seed in (0, 1):
                    order = ('baseline', 'migrated') if (index+eval_seed)%2 == 0 else ('migrated', 'baseline')
                    for mode in order:
                        if (root/'STOP').exists():
                            write(root/'status.json', dict(state='stopped_at_trial_boundary', time=now(), finished=len(rows)))
                            return 0
                        dest = root/f'{case}-s{eval_seed}'/mode
                        dest.mkdir(parents=True)
                        token = str(dest)
                        env = dict(base_env, PYRUA_PAIRED_OWNER=token, PYRUA_PAIR_SEED=str(1700+eval_seed),
                                   PYTHONHASHSEED=str(1700+eval_seed), PYRUA_LOCAL_INSTRUCTION=instruction,
                                   PYRUA_ADMITTED_GPU_UUID=args.gpu)
                        prepare_trial(dest, args.source)
                        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--policy',
                            '--robot', 'robodojo_xpl_rgb', '--arm', 'cells', '--runtime', 'openai',
                            '--primitives', 'no-vla', '--source-root', str(args.source),
                            '--xpolicylab-root', str(args.source/'XPolicyLab'), '--task', task,
                            '--seed', str(layout), '--eval-seed', str(eval_seed), '--out', str(dest),
                            '--model', env['PYRUALEAN_MODEL'], '--base-url', env['PYRUALEAN_BASE_URL'],
                            '--api-key-env', 'OPENAI_API_KEY', '--images', 'on-demand', '--feedback', 'pure',
                            '--image-max-side', '512', '--max-turns', '36', '--budget-s', '300',
                            '--openai-timeout-s', '60', '--openai-max-tokens', '4096', '--openai-nudges', '4',
                            '--openai-extra-body', json.dumps(dict(seed=1700+eval_seed, temperature=0., enable_thinking=False,
                                                      chat_template_kwargs=dict(enable_thinking=False))),
                            '--general-harness-config', str(root/f'config-{mode}.json')]
                        write(root/'status.json', dict(state='running', time=now(), pid=os.getpid(), case=case,
                            layout=layout, eval_seed=eval_seed, mode=mode, finished=len(rows), total=12, episode=str(dest)))
                        print(f'{now()} starting {case} s{eval_seed} {mode}', flush=True)
                        with (dest/'run.log').open('w') as trial_log:
                            proc = admit(root, args.gpu, dest/'admission.json', cmd, env, trial_log)
                            try:
                                exit_code = proc.wait(timeout=900)
                            except subprocess.TimeoutExpired:
                                exit_code = -999
                            finally:
                                cleanup_owned(token)
                                if proc.poll() is None:
                                    proc.terminate()
                                proc.wait(timeout=10)
                        row = dict(case=case, task=task, layout=layout, eval_seed=eval_seed, mode=mode,
                                   exit_code=exit_code, **summarize_trial(dest))
                        row['valid_episode'] = row['status'] in ('completed', 'timeout', 'call_budget') and bool(
                            records(dest/'bench/native-feedback-truth.jsonl'))
                        rows.append(row)
                        write(dest/'scored.json', row)
                        aggregate(root, rows)
                        print(json.dumps({k:row.get(k) for k in ('case','eval_seed','mode','status','valid_episode',
                              'completed','effective_observation_packets','ineffective_wrist_moves')}, ensure_ascii=False), flush=True)
                        if not row['valid_episode']:
                            raise RuntimeError('Infrastructure/invalid episode; batch stopped without counting it as task failure')
            write(root/'status.json', dict(state='complete', time=now(), finished=len(rows), total=12))
    except BaseException as exc:
        write(root/'status.json', dict(state='failed', time=now(), finished=len(rows), error=f'{type(exc).__name__}: {exc}'))
        raise
    finally:
        cleanup_owned(sam_token)
    return 0


if __name__ == '__main__':
    if '--policy' in sys.argv:
        sys.argv.remove('--policy')
        raise SystemExit(policy())
    raise SystemExit(main())
