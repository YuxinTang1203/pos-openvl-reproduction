#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
trial=/home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202
exec "$TRANSFER_PYTHON" -u "$trial/full-tools/dispatch.py" \
 --root "$trial/full-tasks-r1" \
 --authorization "$trial/full-tasks-r1/authorization.json" \
 --runner "$trial/full-tools/run_pair.sh" --resume --workers 8 --max-active 4
