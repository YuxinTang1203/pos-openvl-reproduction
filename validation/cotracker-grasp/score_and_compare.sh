#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
trial=/home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202
export PYTHONPATH="$trial/source/src:$PYTHONPATH"
cd "$trial"
"$TRANSFER_PYTHON" validation/cotracker-grasp/label_sim.py --root outputs/new-sim > outputs/new-labels.log
"$TRANSFER_PYTHON" -u validation/cotracker-grasp/evaluate_samples.py --dataset outputs/new-sim \
 --checkpoint /home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/weights/cotracker/scaled_online.pth \
 --device cuda --out outputs/new-comparison.json
