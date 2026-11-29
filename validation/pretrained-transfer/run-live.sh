#!/usr/bin/env bash
set -eu
repo="$(cd "$(dirname "$0")/../.." && pwd)"
models="${TRANSFER_MODELS:-$repo/assets/pretrained-transfer}"
variant="$1"
trial_root="${TRANSFER_LIVE_OUT:-$repo/outputs/pretrained-transfer/live}"
mkdir -p "$repo/outputs/pretrained-transfer"
cd "$repo"
.venv/bin/python scripts/start_sam3.py --gpu-uuid "${TRANSFER_GPU_UUID:?set TRANSFER_GPU_UUID to the allocated GPU}" --port 47821 > "$repo/outputs/pretrained-transfer/sam-$variant.log" 2>&1 &
sam_pid=$!
trap 'kill -TERM "$sam_pid" 2>/dev/null || true' EXIT
curl -fs --retry 45 --retry-connrefused --retry-delay 1 http://127.0.0.1:47821/health
cd "${ROBODOJO_ROOT:-$repo/../RoboDojo}"
source "${CONDA_BASE:-$repo/../.robodojo-tools/miniforge3}/etc/profile.d/conda.sh"
conda activate RoboDojo
export PYTHONPATH="$repo/source/src:$PWD:$PWD/src:$PWD/XPolicyLab"
export OMNI_KIT_ACCEPT_EULA=YES

for task in ${TRANSFER_TASKS:-general_pickup stack_blocks press_by_number}; do
 case "$task/$variant" in press_by_number/contact|press_by_number/anchored|press_by_number/ggcnn|press_by_number/grconvnet|press_by_number/grconvnet_fit|press_by_number/semantic|press_by_number/verified|press_by_number/recover) continue;; esac
 for layout in ${TRANSFER_LAYOUTS:-23 41}; do
  dest="$trial_root/$task-$layout/$variant"
  if test -s "$dest/result.json"; then continue; fi
  mkdir -p "$dest"
  python -u "$repo/validation/pretrained-transfer/live.py" --task "$task" --layout "$layout" --variant "$variant" --models "$models" --headless --enable_cameras > "$dest/run.log" 2>&1
  if ! test -s "$dest/result.json"; then tail -c 1600 "$dest/run.log"; exit 1; fi
  echo "$task $layout $variant completed"
 done
done
