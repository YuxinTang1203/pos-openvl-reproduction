#!/bin/bash
set -eo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
project=/home/hdd/tangyuxin/projects/PyRUA-Lean
runtime="$project/work/pos-openvl-mapanything-paired-20261119"
source /home/tangyuxin/miniconda3/etc/profile.d/conda.sh
conda activate base
set -a
source "$project/.env.local"
source "$project/runs/robodojo-codex/gateway.env"
set +a
export PYRUALEAN_BASE_URL="${OPENAI_BASE_URL%/}"
if [[ "$PYRUALEAN_BASE_URL" != */v1 ]]; then export PYRUALEAN_BASE_URL="$PYRUALEAN_BASE_URL/v1"; fi
gateway="${OPENAI_BASE_URL#*://}"
gateway="${gateway%%/*}"
export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost,${gateway%%:*}"
export no_proxy="$NO_PROXY" PYRUALEAN_API_KEY_ENV=OPENAI_API_KEY PYRUALEAN_MODEL=qwen3.8-flash
unset PYRUALEAN_SAM3_URL PYRUA_RUNTIME_BUDGETS PYRUA_COHERENT_COMPLETION PYRUA_RETAIN_CAMERA_EVIDENCE
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export SAM3_CHECKPOINT_PATH="$(dirname "$project")/model-weights/sam3.pt"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES
exec "$runtime/.venv/bin/python" "$root/experiment.py" "$@"
