"""Small full-episode comparison of frozen prior and simplified perception.

One GPU per case, sequential versions on that GPU; the two cases run in parallel.
Evaluator-only truth is read after policy exit. Both versions share instrumentation.
"""
import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import paired
from paired import ROOT, now, read, records, write


def perception_override(config, mode, overrides):
    """Keep the paired intervention explicit; planner and budget cannot differ."""
    selected = overrides.get(mode, {})
    if not isinstance(selected, dict) or set(selected)-{'correspondence_backend', 'temporal_tracking'}:
        raise ValueError('Perception comparison only permits matcher and tracking overrides')
    return {**config, **selected}


def score_episode(dest, case):
    result = paired.summarize_trial(dest)
    from pyrualean.perception_quality import quality, observation_gain
    events = records(dest/'observation_phases/events.jsonl')
    seen, packets, raw_packets = set(), [], []
    for e in events:
        if e.get('type') != 'paired_measurement':
            continue
        p = e['packet']
        key = (e['reference'], p.get('evidence_id', p.get('step')))
        if key in seen or p.get('step') != e['native_step']:
            continue
        seen.add(key)
        packets.append(quality(p))
        raw_packets.append(p)
    views = [e for e in events if e.get('type') == 'paired_view']
    moved = [e for e in views if e['after_step'] > e['before_step']]
    useful = [e for e in moved if e['moved'] and (
        observation_gain(e['before'], e['after'])['observed_gain'] > 0 or
        (e['identity_before'] != 'confirmed' and e['identity_after'] == 'confirmed'))]
    if case == 'placement' and (dest/'bench/native-feedback-truth.jsonl').exists():
        from audit_regrasp import evaluate
        audit = evaluate(records(dest/'bench/native-feedback-truth.jsonl'), records(dest/'calls.jsonl'))
        result['regrasp_audit_v2'] = audit
        result['completed'] = audit['completed']
    verified = bool(result['completed'] and (result.get('reported_finish') or {}).get('status') == 'success')
    result.update(observation_packets=len(packets),
        effective_observation_packets=sum(p['visible_points'] > 0 for p in packets),
        visible_points=sum(p['visible_points'] for p in packets),
        local_planes=sum(p['local_planes'] for p in packets),
        functional_parts=sum(p['functional_parts'] for p in packets),
        useful_wrist_moves=len(useful), ineffective_wrist_moves=len(moved)-len(useful),
        physically_verified_finish=verified,
        correctly_confirmed_and_stopped=bool(verified and result.get('physical_steps_after_terminal') == 0))
    # An initialized policy that spends its budget without moving is a valid
    # failure to progress, not an infrastructure failure (truth may be empty).
    result['valid_episode'] = result['status'] in ('completed', 'timeout', 'call_budget')
    result['truth_frames'] = len(records(dest/'bench/native-feedback-truth.jsonl'))
    unified = [e for e in events if e.get('type') == 'perception_observation']
    result['observation_effects'] = dict(scope='Named observation operations; nested entries count once; '
        'ordinary unlabelled planner moves are not inferred to be observation actions.',
        operations=len(unified), moved_operations=sum(e['moved'] for e in unified),
        useful_moved_operations=sum(e['moved'] and e['useful'] for e in unified),
        unproductive_moved_operations=sum(e['moved'] and not e['useful'] for e in unified),
        physical_steps=sum(e['physical_steps'] for e in unified),
        move_calls=sum(len(e['move_calls']) for e in unified),
        by_source={name: dict(operations=sum(e['source'] == name for e in unified),
            moved=sum(e['source'] == name and e['moved'] for e in unified),
            useful=sum(e['source'] == name and e['useful'] for e in unified))
            for name in sorted({e['source'] for e in unified})})
    matches = [m for p in raw_packets for role in ('source', 'destination', 'grasp')
               for m in p.get(role, {}).get('matching_diagnostics', [])]
    result['dino_match_attempts'] = len(matches)
    result['dino_matches_accepted'] = sum(m['status'] == 'ok' for m in matches)
    groups = [c for p in raw_packets for view in p.get('association', {}).values()
              for role in ('source','destination') for c in view.get(role, {}).get('reference_candidates', [])]
    result['dino_association_candidate_groups'] = len(groups)
    result['dino_association_point_checks'] = sum(len(g.get('checks', [])) for g in groups)
    result['dino_association_candidates_accepted'] = sum(g['accepted'] for g in groups)
    tracks = [e for e in records(dest/'general_harness/events.jsonl')
              if e.get('event',e.get('type')) == 'continuous_perception']
    result['continuous_observation'] = dict(calls=len(tracks),
        observed_clips=sum(e.get('status') == 'observed' for e in tracks),
        pose_updates=sum(e.get('geometry', {}).get('status') == 'ok' for e in tracks),
        visible_point_observations=sum(e.get('visible_points', 0) for e in tracks))
    # A model allocation failure must not silently appear as zero-quality
    # perception in a scientific comparison. Keep the physical episode result.
    failures=[]
    for e in events:
        packet=e.get('report',{}).get('features',{})
        detail=packet.get('detail','')
        if 'out of memory' in detail.lower() and detail not in failures:
            failures.append(detail)
    result['perception_resource_failures']=failures
    result['valid_perception_comparison']=bool(result['valid_episode'] and not failures)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--prior-source', type=Path, required=True)
    p.add_argument('--current-source', type=Path, default=ROOT/'source')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--authorization', type=Path, required=True)
    p.add_argument('--sam-port', type=int, default=47932)
    p.add_argument('--local-sam', action='store_true', help='Run SAM3 in each policy process on its admitted GPU')
    p.add_argument('--comparison', default='Prior complex generic implementation vs simplified generic implementation; DINOv2 kept in both.')
    p.add_argument('--case', action='append')
    p.add_argument('--cases-json', type=Path, help='Evaluation instructions, independent of policy code')
    p.add_argument('--eval-seed', type=int, default=0)
    p.add_argument('--grasp-target-label', help='Offline evaluator label for a grasp-only probe')
    p.add_argument('--budget-s', type=int, default=300)
    p.add_argument('--runtime-budgets', type=Path, help='Pin auxiliary budgets for a total-time-only comparison')
    p.add_argument('--perception-overrides', type=Path, help='Per-mode matcher/tracking settings; all other configuration stays equal')
    p.add_argument('--wait-gpu-s', type=int, default=0)
    p.add_argument('--mode', action='append', choices=('prior', 'simple'))
    p.add_argument('--first-mode', choices=('prior', 'simple'),
                   help='Explicit paired order; otherwise alternate the first mode across case lanes')
    a = p.parse_args()
    if a.budget_s <= 0 or a.wait_gpu_s < 0:
        raise ValueError('Invalid time budget')
    runtime_budgets = read(a.runtime_budgets) if a.runtime_budgets else {}
    perception_overrides = read(a.perception_overrides) if a.perception_overrides else {}
    cases, modes = a.case or ['placement', 'alignment0'], a.mode or ['prior', 'simple']
    from run_local_loop import CASES
    case_definitions = read(a.cases_json) if a.cases_json else CASES
    if any(c not in case_definitions for c in cases):
        raise ValueError('Unknown evaluation case')
    model_seed = 1700+a.eval_seed
    total = len(cases) * len(modes)
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(a.authorization, root/'authorization.json')
    from gpu_run import inventory, idle, unreserved, inherited_lease_fd, acquire
    released = read(a.authorization)['released_uuids']
    needed = len(cases) + (not a.local_sam)
    wait_deadline = time.monotonic()+a.wait_gpu_s
    while True:
        xml = subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True)
        gpu_rows = inventory(xml, lambda pid: Path(f'/proc/{pid}').stat().st_uid)
        free=[]
        for g in gpu_rows:
            if g['uuid'] not in released or not idle(g,os.getuid()):continue
            fd=inherited_lease_fd(g['uuid'])
            if fd is None:
                if unreserved(g['uuid']):free.append(g['uuid'])
            else:
                lease=acquire(g['uuid'],inherited_fd=fd)
                if lease is not None:
                    free.append(g['uuid']);lease.close()
        if len(free) >= needed:
            break
        write(root/'status.json', dict(state='waiting_for_gpu', time=now(), pid=os.getpid(), needed=needed))
        if time.monotonic() >= wait_deadline or (root/'STOP').exists():
            raise RuntimeError('No authorized idle GPU before the launch deadline; no policy started')
        time.sleep(min(30, max(0, wait_deadline-time.monotonic())))
    sam_gpu = None if a.local_sam else free[0]
    case_gpus = free[:len(cases)] if a.local_sam else free[1:needed]
    index_rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
    indices = {u.strip(): int(i) for i, u in (s.split(',') for s in index_rows.splitlines())}
    (root/'inventory.xml').write_text(xml)
    frozen = {}
    hashes = {}
    for mode, source in [('prior', a.prior_source), ('simple', a.current_source)]:
        frozen[mode] = root/'frozen'/mode/'source'
        shutil.copytree(source, frozen[mode], ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        hashes[mode] = {str(f.relative_to(frozen[mode])): hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in sorted(frozen[mode].rglob('*.py'))}
        config = perception_override(read(a.config), mode, perception_overrides)
        config['openvl']['config'] = str(frozen[mode]/'integrations/migrations/openvl/capabilities_visual.yml')
        config['part_dinov2_assets'] = str(a.assets)
        config['active_perception'] = dict(memory=True, view_selection=True, max_age_steps=64)
        write(root/f'config-{mode}.json', config)
    write(root/'protocol.json', dict(created=now(), cases={k: case_definitions[k] for k in cases},
        modes=modes,
        eval_seed=a.eval_seed, model_seed=model_seed, model=os.environ['PYRUALEAN_MODEL'], budget_s=a.budget_s, max_turns=36,
        runtime_budget_overrides=runtime_budgets,
        perception_overrides=perception_overrides,
        grasp_target_label=a.grasp_target_label,
        source_sha256=hashes, sam_gpu=sam_gpu, case_gpus=dict(zip(cases, case_gpus)),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        comparison=a.comparison, sam_mode='local' if a.local_sam else 'private_service',
        first_mode=a.first_mode,
        scheduling='Case lanes run concurrently; paired versions sequential on the same GPU; explicit first_mode or alternating case order.',
        metric_scope='Accepted geometry is coverage, not ground-truth accuracy. Legacy wrist metrics cover reobserve; '
                     'observation_effects covers all instrumented observation operations without nested duplication.',
        isolation='Evaluator truth is read only after policy exit. Model seeding is best effort.'))
    base = dict(os.environ, PYRUALEAN_SAM3_URL=f'http://127.0.0.1:{a.sam_port}',
        ROBODOJO_MAX_BASH_RETRIES='1', ROBODOJO_FATAL_RESTART_COUNT='3',
        OMNI_KIT_ACCEPT_EULA='YES', ACCEPT_EULA='Y', PYTHONDONTWRITEBYTECODE='1')
    if a.local_sam:
        base.pop('PYRUALEAN_SAM3_URL', None)
    if runtime_budgets:
        base['PYRUA_RUNTIME_BUDGETS'] = json.dumps(runtime_budgets)
    rows, running, lock = [], {}, threading.Lock()

    def status(state='running', **extra):
        write(root/'status.json', dict(state=state, time=now(), pid=os.getpid(), finished=len(rows),
            total=total, running=running, **extra))

    def lane(case, gpu, order):
        task, layout, _, instruction = case_definitions[case]
        for mode in order:
            if mode not in modes:
                continue
            if (root/'STOP').exists():
                return
            dest = root/f'{case}-s{a.eval_seed}'/mode
            dest.mkdir(parents=True)
            paired.prepare_trial(dest, a.source)
            env = dict(base, PYTHONPATH=str(frozen[mode]/'src')+os.pathsep+os.environ.get('PYTHONPATH', ''),
                PYRUA_INTERACTION_SOURCE=str(frozen[mode]/'src'), PYRUA_PAIRED_OWNER=str(dest),
                PYRUA_PAIR_SEED=str(model_seed), PYTHONHASHSEED=str(model_seed), PYRUA_LOCAL_INSTRUCTION=instruction,
                PYRUA_ADMITTED_GPU_UUID=gpu,
                ROBODOJO_KIT_ARGS=f'--/renderer/activeGpu={indices[gpu]} --/renderer/multiGpu/enabled=false --/physics/cudaDevice=0')
            cmd = [sys.executable, '-u', str(ROOT/'validation/perception-loop/paired.py'), '--policy',
                '--robot', 'robodojo_xpl_rgb', '--arm', 'cells', '--runtime', 'openai', '--primitives', 'no-vla',
                '--source-root', str(a.source), '--xpolicylab-root', str(a.source/'XPolicyLab'),
                '--task', task, '--seed', str(layout), '--eval-seed', str(a.eval_seed), '--out', str(dest),
                '--model', env['PYRUALEAN_MODEL'], '--base-url', env['PYRUALEAN_BASE_URL'],
                '--api-key-env', 'OPENAI_API_KEY', '--images', 'on-demand', '--feedback', 'pure',
                '--image-max-side', '512', '--max-turns', '36', '--budget-s', str(a.budget_s), '--openai-timeout-s', '60',
                '--openai-max-tokens', '4096', '--openai-nudges', '4', '--openai-extra-body',
                json.dumps(dict(seed=model_seed, temperature=0., enable_thinking=False,
                                chat_template_kwargs=dict(enable_thinking=False))),
                '--general-harness-config', str(root/f'config-{mode}.json')]
            with lock:
                running[case] = dict(mode=mode, episode=str(dest), gpu=gpu)
                status()
            print(f'{now()} starting {case} {mode}', flush=True)
            with (dest/'run.log').open('w') as log:
                deadline = time.monotonic()+a.wait_gpu_s
                while True:
                    proc = paired.admit(root, gpu, dest/'admission.json', cmd, env, log)
                    try:
                        code = proc.wait(timeout=a.budget_s+600)
                    except subprocess.TimeoutExpired:
                        code = -999
                    finally:
                        paired.cleanup_owned(str(dest))
                        if proc.poll() is None:
                            proc.terminate()
                        proc.wait(timeout=10)
                    admission = read(dest/'admission.json') if (dest/'admission.json').exists() else {}
                    if admission.get('admitted') is not False or time.monotonic() >= deadline:
                        break
                    if (root/'STOP').exists():
                        return
                    with lock:
                        status('waiting_for_gpu')
                    time.sleep(min(30, max(0, deadline-time.monotonic())))
            row = dict(case=case, mode=mode, task=task, layout=layout, eval_seed=a.eval_seed,
                       exit_code=code, **score_episode(dest, case))
            if a.grasp_target_label and row['valid_episode']:
                from grasp_only import Case, score as grasp_score
                label = row['selected_offline'] if a.grasp_target_label == 'selected' else a.grasp_target_label
                row['grasp_probe'] = (grasp_score(dest, Case(task, layout, instruction, label)) if label else
                                      dict(grasp_success=False, reason='no_selected_instance'))
                row['completed'] = row['grasp_probe']['grasp_success']
                row['completion_basis'] = 'grasp_only_offline_rigid_motion'
                confirmations = row['identity_scoring']['rgb_feedback']
                row['grasp_correctly_confirmed'] = any(r['truth'] == 'carried' and
                    r.get('evaluator_instance') == label and r.get('status') == 'confirmed'
                    for r in confirmations)
                row['physically_verified_finish'] = bool(row['completed'] and row['grasp_correctly_confirmed'] and
                    (row.get('reported_finish') or {}).get('status') == 'success')
                confirmed_steps = [r['after_native_step'] for r in confirmations if r['truth'] == 'carried' and
                    r.get('evaluator_instance') == label and r.get('status') == 'confirmed']
                row['physical_steps_after_confirmation'] = row['native_steps']-min(confirmed_steps) if confirmed_steps else None
                row['correctly_confirmed_and_stopped'] = bool(row['physically_verified_finish'] and
                    row['physical_steps_after_confirmation'] == 0)
            write(dest/'scored.json', row)
            with lock:
                rows.append(row)
                running.pop(case, None)
                write(root/'summary.json', dict(updated=now(), episodes=rows, expected_episodes=total))
                status()
            print(json.dumps({k:row[k] for k in ('case','mode','status','completed','visible_points',
                  'functional_parts','ineffective_wrist_moves','valid_episode')}), flush=True)
            if not row['valid_episode']:
                raise RuntimeError(f'Invalid episode: {case} {mode}; inspect its logs')
            if not row['valid_perception_comparison']:
                raise RuntimeError(f'Perception GPU allocation failed: {case} {mode}; comparison invalid, raw result preserved')

    token = str(root)+':sam'
    sam_env = dict(base, PYRUA_PAIRED_OWNER=token, PYRUA_ADMITTED_GPU_UUID=sam_gpu)
    def order(index):
        first = a.first_mode or ('prior' if index % 2 == 0 else 'simple')
        return (first, 'simple' if first == 'prior' else 'prior')
    try:
        if a.local_sam:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(cases)) as pool:
                futures = [pool.submit(lane, c, g, order(i))
                           for i, (c, g) in enumerate(zip(cases, case_gpus))]
                for f in concurrent.futures.as_completed(futures):
                    f.result()
            status('complete')
            return
        status('starting_sam')
        with (root/'sam.log').open('w') as log:
            sam = paired.admit(root, sam_gpu, root/'sam-admission.json', [sys.executable, '-u', '-m',
                'pyrualean.hosts.sam3_service', '--gpu', '0', '--port', str(a.sam_port),
                '--audit', str(root/'sam-requests.jsonl')], sam_env, log)
            for _ in range(180):
                if sam.poll() is not None:
                    raise RuntimeError('SAM failed; see sam.log')
                try:
                    with urllib.request.urlopen(base['PYRUALEAN_SAM3_URL']+'/health', timeout=1) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('SAM readiness timeout')
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(lane, c, g, order(i))
                           for i, (c, g) in enumerate(zip(cases, case_gpus))]
                for f in concurrent.futures.as_completed(futures):
                    f.result()
        status('complete')
    except BaseException as exc:
        status('failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        paired.cleanup_owned(token)


if __name__ == '__main__':
    main()
