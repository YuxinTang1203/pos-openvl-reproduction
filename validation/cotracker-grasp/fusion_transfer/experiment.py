"""Run the archived fusion benchmark and score only official complete tasks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
ARCHIVE = PROJECT / 'work/openvl-outcome-multitask-20261119'
BENCH = ARCHIVE / 'stack_blocks-fusion/robodojo'
DEPLOY = Path('XPolicyLab/policy/PyRUA_Paired/deploy.yml')
RUNTIME = PROJECT / 'work/pos-openvl-mapanything-paired-20261119'
STUDY = PROJECT / 'work/pos-openvl-transfer-20261202/outputs/transfer-study'
GUARD = ROOT.parent / 'full-tasks-r1/validation/transfer-study/gpu_run.py'
TASKS = {'stack_blocks': 0, 'insert_tubes': 54}
MODES = ('fusion', 'tracker', 'tracker_dino')


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def manifest(source):
    return {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.rglob('*')) if p.is_file() and p.suffix != '.pyc'}


def prepare():
    source = ROOT / 'source-fusion'
    shutil.copytree(ARCHIVE / 'source', source, symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    hashes = manifest(source)
    archive_hashes = manifest(ARCHIVE / 'source')
    assert all(archive_hashes[name] == sha for name, sha in hashes.items())
    config = yaml.safe_load((BENCH / DEPLOY).read_text())
    write(ROOT / 'protocol.json', dict(tasks=TASKS, modes=MODES, eval_seed=0,
        budget_s=config['budget_s'], max_turns=config['max_turns'], model=config['model'],
        reasoning_effort=config['reasoning_effort'], archived_source=str(ARCHIVE / 'source'),
        archived_deploy_sha256=hashlib.sha256((BENCH / DEPLOY).read_bytes()).hexdigest(),
        source_sha256=hashes))


def run(task, mode):
    layout = TASKS[task]
    source = ROOT / ('source-fusion' if mode == 'fusion' else 'source-tracker')
    job = ROOT / 'runs' / f'{task}-l{layout}' / mode
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    devices = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
    index = next(number.strip() for number, uuid in (line.split(',') for line in devices.splitlines())
                 if uuid.strip() == gpu)
    job.mkdir(parents=True, exist_ok=False)
    bench = shutil.copytree(BENCH, job / 'bench', symlinks=True,
                            ignore=shutil.ignore_patterns('eval_result', '__pycache__'))
    config = yaml.safe_load((BENCH / DEPLOY).read_text())
    config['migration']['openvl']['config'] = str(source / 'integrations/migrations/openvl/capabilities_visual.yml')
    config['result_dir'] = str(job / 'episodes')
    (bench / DEPLOY).write_text(yaml.safe_dump(config, sort_keys=False))
    run_id = f'fusion-track-{task}-l{layout}-{mode}'
    layouts = bench / 'Assets/Eval_Layout/RoboDojo/arx_x5/0'
    ids = {int(p.stem.removeprefix(task + '_')) for p in layouts.glob(f'{task}_*.json')
           if p.stem.removeprefix(task + '_').isdigit()}
    assert layout in ids
    info = 'ckpt_name=no-checkpoint,action_type=joint'
    official = bench / f'eval_result/RoboDojo/{task}/PyRUA_Paired/arx_x5/0_{info}'
    official.mkdir(parents=True)
    write(official / f'_resume_{run_id}.json', dict(run_id=run_id, save_dir=str(official / run_id),
        task_name=task, policy_name='PyRUA_Paired', config_name='arx_x5', eval_seed=0,
        additional_info=info, success_nums=0, fail_nums=0, unstable_nums=0, total_score=0,
        completed_layout_ids=[], abandoned_layout_ids=sorted(ids - {layout}), details={}, restart_count=0))
    paths = [source / 'src', RUNTIME / 'runtime-dependencies', RUNTIME / 'vendor/python_deps']
    if mode != 'fusion':
        paths.append(STUDY / 'vendor/co-tracker')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), ROBODOJO_RUN_ID=run_id,
        ROBODOJO_SOURCE_ROOT=str(bench), ROBODOJO_XPOLICYLAB_ROOT=str(bench / 'XPolicyLab'),
        PYRUALEAN_RESULT_DIR=str(job / 'episodes'), ROBODOJO_MAX_BASH_RETRIES='0',
        ROBODOJO_NUM_ENVS='1', EVAL_ENV_TYPE='sim', PYRUA_ADMITTED_GPU_UUID=gpu,
        FUSION_TRACKING_MODE=mode, PYRUA_COTRACKER_DEVICE='cpu',
        PYRUA_COTRACKER_CHECKPOINT=str(PROJECT / 'work/openvl-perception-sweep-20261120/weights/cotracker/scaled_online.pth'),
        FUSION_DINO_ASSETS=str(STUDY / 'dino-assets'),
        FUSION_DINO_CHECKPOINT=str(STUDY / 'torch/hub/checkpoints/dinov2_vitl14_pretrain.pth'))
    # The archived split launcher sets the simulator's physical ordinal and the
    # policy server's UUID independently, after the external guard has admitted both.
    env.pop('CUDA_VISIBLE_DEVICES')
    command = ['bash', 'scripts/robodojo.sh', 'eval', '--policy-dir', str(DEPLOY.parent),
               '--task', task, '--ckpt', 'no-checkpoint', '--policy-env', str(RUNTIME / '.venv'),
               '--eval-env', 'RoboDojo', '--env-cfg', 'arx_x5', '--action-type', 'joint',
               '--seed', '0', '--policy-gpu', gpu, '--env-gpu', index, '--eval-num', '1']
    print(f'START {task} layout {layout} {mode} on GPU {index}', flush=True)
    with (job / 'run.log').open('x') as log:
        code = subprocess.call(command, cwd=bench, env=env, stdout=log, stderr=subprocess.STDOUT)
    episode_files = list((job / 'episodes').glob('*/result.json'))
    official_file = official / run_id / '_result.json'
    result = json.loads(episode_files[0].read_text()) if len(episode_files) == 1 else {}
    table = json.loads(official_file.read_text())['details'] if official_file.is_file() else {}
    detail = next((row for row in table.values() if row.get('layout_id') == layout), {})
    tracking_path = episode_files[0].with_name('tracking-evidence.jsonl') if len(episode_files) == 1 else None
    events = ([json.loads(line) for line in tracking_path.read_text().splitlines()]
              if tracking_path and tracking_path.is_file() else [])
    valid = type(detail.get('success')) is bool and result.get('task') == task and result.get('seed') == layout
    context = episode_files[0].with_name('messages.json') if episode_files else None
    messages = json.loads(context.read_text()) if context and context.is_file() else []
    if isinstance(messages, dict):
        messages = messages.get('messages', [])
    deliveries = sum(row.get('role') == 'tool' and '"grasp_motion_evidence"' in str(row.get('content'))
                     for row in messages)
    summary = dict(task=task, layout=layout, mode=mode, gpu_uuid=gpu, process_returncode=code,
        valid=valid, official_success=detail.get('success') if valid else None,
        official_score=detail.get('score') if valid else None,
        official_result=str(official_file), status=result.get('status'),
        policy_wall_s=result.get('policy_wall_s'), native_steps=result.get('env_steps'),
        model_tool_feedback_with_tracking=deliveries, tracking_events=events)
    write(job / 'scored.json', summary)
    print(f'DONE {task} {mode} valid={valid} official={summary["official_success"]}', flush=True)
    return 0 if valid else 1


def dispatch(task, mode, uuid):
    layout = TASKS[task]
    admission = ROOT / 'admissions' / f'{task}-l{layout}-{mode}.json'
    if admission.exists() and json.loads(admission.read_text()).get('admitted'):
        raise ValueError(f'Already admitted: {admission}')
    command = [sys.executable, str(GUARD), '--uuid', uuid,
               '--authorization', str(ROOT / 'authorization.json'), '--record', str(admission),
               '--', sys.executable, __file__, 'run', task, mode]
    for _ in range(180):
        result = subprocess.run(command, capture_output=True, text=True)
        record = json.loads(admission.read_text())
        if record.get('admitted'):
            print(result.stdout, result.stderr, end='', flush=True)
            return result.returncode
        time.sleep(20)
    return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'dispatch'])
    parser.add_argument('task', nargs='?', choices=TASKS)
    parser.add_argument('mode', nargs='?', choices=MODES)
    parser.add_argument('--uuid', default='auto')
    arguments = parser.parse_args()
    if arguments.command == 'prepare':
        prepare()
    elif arguments.command == 'dispatch':
        sys.exit(dispatch(arguments.task, arguments.mode, arguments.uuid))
    else:
        sys.exit(run(arguments.task, arguments.mode))
