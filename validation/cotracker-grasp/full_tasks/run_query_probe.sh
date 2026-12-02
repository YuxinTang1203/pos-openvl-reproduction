#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
root=/home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202/full-tasks-r1
export PYTHONPATH="$root/source/src:$PYTHONPATH"
export SAM3_CHECKPOINT_PATH=/home/hdd/tangyuxin/projects/model-weights/sam3.pt
cd "$root"
# An explicit GPU may be reused after every pair is dispatched and this GPU's
# pair has exited. Never borrow a GPU between the two modes of an active pair.
probe_gpu="${1:-}"
"$TRANSFER_PYTHON" - "$root" "$probe_gpu" <<'PY'
import json,sys,time
from pathlib import Path
root=Path(sys.argv[1]);gpu=sys.argv[2]
while True:
    status=json.loads((root/'queue/status.json').read_text())
    finished=status['finished_operations'];active=status['active']
    all_done=not active and finished==status['planned_operations']
    released=gpu and finished+len(active)==status['planned_operations'] and gpu not in {r['gpu'] for r in active.values()}
    if all_done or released:
        auth=json.loads((root/'authorization.json').read_text())
        if gpu:
            assert gpu in auth['released_uuids']
            auth['released_uuids']=[gpu]
        out=root/'query-probe';out.mkdir(exist_ok=True)
        (out/'authorization.json').write_text(json.dumps(auth,indent=2))
        (out/'queue-admission.json').write_text(json.dumps(status,indent=2))
        break
    time.sleep(20)
PY
for attempt in $(seq 1 180); do
    if "$TRANSFER_PYTHON" validation/transfer-study/gpu_run.py \
        --authorization "$root/query-probe/authorization.json" --record "$root/query-probe/admission.json" -- \
        "$TRANSFER_PYTHON" /home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202/full-tools/query_probe.py \
        --episode "$root/outputs/insert_tubes-l0/insert_tubes-l0-s0/simple" --out "$root/query-probe"; then
        exit 0
    fi
    # An admitted computation failure must remain visible, without repeated runs.
    if "$TRANSFER_PYTHON" - "$root/query-probe/admission.json" <<'PY'
import json,sys
sys.exit(0 if json.load(open(sys.argv[1])).get('admitted') else 1)
PY
    then exit 1; fi
    sleep 20
done
exit 1
