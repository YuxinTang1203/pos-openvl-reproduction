"""Launch a single task only on an explicitly released, idle physical GPU UUID."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone


def inventory(xml, uid_for_pid):
    rows = []
    for gpu in ET.fromstring(xml).findall('gpu'):
        processes = []
        for p in gpu.findall('./processes/process_info'):
            pid = int(p.findtext('pid'))
            try:
                uid = uid_for_pid(pid)
            except (OSError, KeyError):
                uid = None
            processes.append(dict(pid=pid, type=p.findtext('type'), uid=uid))
        rows.append(dict(uuid=gpu.findtext('uuid'), processes=processes))
    return rows


def idle(gpu, uid):
    # Pure graphics from this UID are allowed; compute, foreign and unknown
    # processes are never admitted, including another job of our own user.
    return all(p['uid'] == uid and p['type'] == 'G' for p in gpu['processes'])


def acquire(uuid, lockdir=None, inherited_fd=None):
    """Hold a GPU reservation, optionally sharing the parent's inherited lease."""
    lockdir = Path(lockdir) if lockdir is not None else Path('/tmp')/f'perception-gpu-locks-{os.getuid()}'
    lockdir.mkdir(mode=0o700,exist_ok=True)
    path=lockdir/uuid
    if inherited_fd is not None:
        expected,actual=path.stat(),os.fstat(inherited_fd)
        if (expected.st_dev,expected.st_ino)!=(actual.st_dev,actual.st_ino):
            raise ValueError('Inherited GPU lease does not match its UUID')
        lock=os.fdopen(os.dup(inherited_fd),'a')
    else:
        lock=path.open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def inherited_lease_fd(uuid, env=None):
    env=os.environ if env is None else env
    return int(env['PYRUA_GPU_LEASE_FD']) if env.get('PYRUA_GPU_LEASE_UUID')==uuid else None


def unreserved(uuid, lockdir=None):
    """Scheduling hint; a subprocess gap in another leased job is not a free GPU."""
    lock=acquire(uuid,lockdir)
    if lock is None:return False
    lock.close()
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--uuid', default='auto', help='Physical UUID or auto among authorized idle GPUs')
    p.add_argument('--authorization', required=True)
    p.add_argument('--record', type=Path, required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    auth = json.loads(Path(a.authorization).read_text())
    candidates = auth['released_uuids'] if a.uuid == 'auto' else [a.uuid]
    if not auth['user_instruction'] or any(u not in auth['released_uuids'] for u in candidates):
        raise SystemExit('No explicit release for requested GPU')
    lockdir = Path('/tmp') / f'perception-gpu-locks-{os.getuid()}'
    lockdir.mkdir(mode=0o700, exist_ok=True)
    a.record.parent.mkdir(parents=True, exist_ok=True)
    skipped = []
    for uuid in candidates:
        lease_fd=inherited_lease_fd(uuid)
        lock=acquire(uuid,lockdir,lease_fd)
        if lock is None:
            skipped.append(dict(uuid=uuid, reason='cooperating_job_lock'))
            continue
        with lock:
            # Recheck under the per-GPU lock immediately before each launch.
            xml = subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True)
            rows = inventory(xml, lambda pid: Path(f'/proc/{pid}').stat().st_uid)
            gpu = next((row for row in rows if row['uuid'] == uuid), None)
            if gpu is None or not idle(gpu, os.getuid()):
                skipped.append(dict(uuid=uuid, reason='occupied_or_unowned', gpu=gpu))
                continue
            a.record.with_suffix('.xml').write_text(xml)
            record = dict(time=datetime.now(timezone.utc).isoformat(), user=pwd.getpwuid(os.getuid()).pw_name,
                          authorization=auth, gpu=gpu, command=a.command, admitted=True, skipped=skipped,
                          inherited_pair_lease=lease_fd is not None)
            a.record.write_text(json.dumps(record, indent=2))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS='3', MKL_NUM_THREADS='3')
            env.pop('PYRUA_GPU_LEASE_FD',None)
            env.pop('PYRUA_GPU_LEASE_UUID',None)
            command = a.command[1:] if a.command[:1] == ['--'] else a.command
            if not command:
                raise SystemExit('Missing command')
            completed = subprocess.run(command, env=env)
            record['exit_code'] = completed.returncode
            a.record.write_text(json.dumps(record, indent=2))
            sys.exit(completed.returncode)
    a.record.write_text(json.dumps(dict(admitted=False, skipped=skipped, authorization=auth), indent=2))
    raise SystemExit('No authorized idle GPU; no job launched')


if __name__ == '__main__':
    main()
