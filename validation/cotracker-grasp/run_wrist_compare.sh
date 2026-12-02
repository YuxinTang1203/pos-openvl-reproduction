#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
trial=/home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202
export PYTHONPATH="$trial/source/src:$PYTHONPATH"
cd "$trial"
"$TRANSFER_PYTHON" -u validation/cotracker-grasp/compare_wrist.py --root outputs/wrist-sim-r2 --out outputs/wrist-comparison-r2 \
 --sam-checkpoint /home/hdd/tangyuxin/projects/model-weights/sam3.pt \
 --checkpoint /home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/weights/cotracker/scaled_online.pth
