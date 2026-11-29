#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
source .env.robodojo
source .env.qwen
: "${OPENAI_API_KEY:?Qwen credential is required}"
export PYRUALEAN_SAM3_URL=http://127.0.0.1:47821
export PYRUA_ADMITTED_GPU_UUID=GPU-4adf5167-8142-5186-19fc-e28f21036de6
export EVAL_NUM=2
export OMP_NUM_THREADS=4
export HF_HOME=/tmp/pyr-molmo-cache
export HF_HUB_OFFLINE=1
export PYRUA_MOLMO_LOW_VRAM=1
task=$1
policy=$2
export ROBODOJO_RUN_ID="part-paired-v1-${task}-${policy}"
export PYRUALEAN_RESULT_DIR="$root/outputs/formal-part-grounding/$task/$policy"
mkdir -p "$PYRUALEAN_RESULT_DIR"
bash "$BENCHMARK_ROOT/XPolicyLab/policy/$policy/eval.sh" RoboDojo "$task" no-checkpoint arx_x5 joint 0 "$PYRUA_ADMITTED_GPU_UUID" 0 "$PYRUALEAN_POLICY_ENV" "$ROBODOJO_SIM_ENV" > "$PYRUALEAN_RESULT_DIR/launcher.log" 2>&1
