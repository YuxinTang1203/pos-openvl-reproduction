#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
set -a
source /home/hdd/tangyuxin/projects/PyRUA-Lean/.env.local
source /home/hdd/tangyuxin/projects/PyRUA-Lean/runs/robodojo-codex/gateway.env
set +a
unset https_proxy http_proxy ALL_PROXY all_proxy HTTPS_PROXY HTTP_PROXY
trial=/home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202
study_root="$trial/online-r5"
export PYTHONPATH="$study_root/source/src:$PYTHONPATH"
export PATH="$(dirname "$TRANSFER_PYTHON"):$PATH"
export NO_PROXY='*' no_proxy='*'
export PYRUALEAN_MODEL=qwen3.8-flash
export PYRUALEAN_BASE_URL="${OPENAI_BASE_URL%/}"
[[ "$PYRUALEAN_BASE_URL" == */v1 ]] || export PYRUALEAN_BASE_URL="$PYRUALEAN_BASE_URL/v1"
export SAM3_CHECKPOINT_PATH=/home/hdd/tangyuxin/projects/model-weights/sam3.pt
if [[ "${2:-retain}" == control ]]; then
 export PYRUA_RETAIN_CAMERA_EVIDENCE=0
elif [[ "${2:-retain}" == retain ]]; then
 export PYRUA_RETAIN_CAMERA_EVIDENCE=1
else
 exit 2
fi
cd "$study_root"
exec "$TRANSFER_PYTHON" -u validation/perception-loop/compare_versions.py \
 --out "$study_root/outputs/${3:-${2:-retain}}-seed-${1:-0}" --local-sam \
 --prior-source "$study_root/source" --current-source "$study_root/source" \
 --config /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-perception-paired-20261202/outputs/paired-r2/config-migrated.json \
 --source /home/hdd/tangyuxin/projects/RoboDojo --assets "$study/dino-assets" \
 --authorization "${ONLINE_AUTHORIZATION:-/home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-simple-20261202/outputs/authorization.json}" \
 --case wood --mode simple --cases-json "$study_root/cases.json" --grasp-target-label selected \
 --eval-seed "${1:-0}" --budget-s 600 --wait-gpu-s 3600 \
 --comparison 'Frozen current PoS+OpenVL with identical automatic pre-close views; LK prior vs CoTracker3 simple. Camera evidence retention off/on diagnostic, fixed CoTracker3 backend and 600s budget; common public pregrasp setup.'
