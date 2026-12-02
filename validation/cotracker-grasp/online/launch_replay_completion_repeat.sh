#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
set -a
source /home/hdd/tangyuxin/projects/PyRUA-Lean/.env.local
source /home/hdd/tangyuxin/projects/PyRUA-Lean/runs/robodojo-codex/gateway.env
set +a
unset https_proxy http_proxy ALL_PROXY all_proxy HTTPS_PROXY HTTP_PROXY
trial=/home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202
export PYTHONPATH="$trial/online-r6g/source/src:$PYTHONPATH"
export PYRUALEAN_BASE_URL="${OPENAI_BASE_URL%/}" NO_PROXY='*' no_proxy='*'
exec "$TRANSFER_PYTHON" -u "$trial/online/replay_completion.py" --root "$trial/outputs/wrist-sim-r2" --reports "$trial/outputs/wrist-native-r2/comparison.json" --out "$trial/online-r6g/audit-replay-seed-1" --model-seed 1701
