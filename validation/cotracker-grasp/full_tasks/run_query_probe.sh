#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
root=/home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202/full-tasks-r1
export PYTHONPATH="$root/source/src:$PYTHONPATH"
export SAM3_CHECKPOINT_PATH=/home/hdd/tangyuxin/projects/model-weights/sam3.pt
cd "$root"
# Keep all full-task pairs ahead of this exploratory read-only replay.
"$TRANSFER_PYTHON" - "$root" <<'PY'
import json,sys,time
from pathlib import Path
root=Path(sys.argv[1])
while True:
    status=json.loads((root/'queue/status.json').read_text())
    if not status['active'] and status['finished_operations']==status['planned_operations']:
        break
    time.sleep(20)
PY
for attempt in $(seq 1 180); do
    if "$TRANSFER_PYTHON" validation/transfer-study/gpu_run.py \
        --authorization "$root/authorization.json" --record "$root/query-probe/admission.json" -- \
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
