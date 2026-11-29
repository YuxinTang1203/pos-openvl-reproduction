#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
robodojo="${ROBODOJO_ROOT:-$repo/../RoboDojo}"
out="${SAM3_GRASP_OUT:-$repo/outputs/sam3-grasp-ab}"
python="${ROBODOJO_PYTHON:-$repo/../.robodojo-tools/miniforge3/envs/RoboDojo/bin/python}"
gpu="${SAM3_GRASP_GPU_UUID:?Set SAM3_GRASP_GPU_UUID to the allocated physical GPU UUID}"
port="${SAM3_GRASP_PORT:-47829}"
read -ra layouts <<< "${SAM3_GRASP_LAYOUTS:-23 41}"

mkdir -p "$out"
out="$(cd "$out" && pwd)"
cd "$repo"
.venv/bin/python -u scripts/start_sam3.py --gpu-uuid "$gpu" --port "$port" \
    --min-free-mib 13000 > "$out/sam3.log" 2>&1 &
sam_pid=$!
trap 'kill -TERM "$sam_pid" 2>/dev/null || true' EXIT
for ((attempt=0; attempt<90; attempt++)); do
    if ! kill -0 "$sam_pid" 2>/dev/null; then
        cat "$out/sam3.log" >&2
        exit 1
    fi
    if curl -fsS "http://127.0.0.1:$port/health" > "$out/sam3-health.json" 2>/dev/null; then
        break
    fi
    sleep 1
done
if ! test -s "$out/sam3-health.json"; then
    cat "$out/sam3.log" >&2
    exit 1
fi

cd "$robodojo"
export PYTHONPATH="$repo/source/src:$robodojo:$robodojo/src:$robodojo/XPolicyLab"
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_VISIBLE_DEVICES="$gpu"

for task in general_pickup stack_blocks; do
    if ! "$python" -u "$repo/validation/sam3-grasp/run.py" --task "$task" \
        --layouts "${layouts[@]}" --out "$out" --sam "http://127.0.0.1:$port" \
        --headless --enable_cameras > "$out/$task.log" 2>&1; then
        tail -80 "$out/$task.log" >&2
        exit 1
    fi
    "$repo/.venv/bin/python" "$repo/validation/sam3-grasp/run.py" --out "$out" \
        --score-only > "$out/summary.json"
done
