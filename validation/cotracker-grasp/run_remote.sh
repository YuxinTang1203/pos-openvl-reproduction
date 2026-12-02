#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
trial=/home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202
sim=/home/hdd/tangyuxin/projects/RoboDojo
export PYTHONPATH="$trial/source/src:$sim:$sim/src:$sim/XPolicyLab:$PYTHONPATH"
export OMNI_KIT_ACCEPT_EULA=YES
mkdir -p "$trial/outputs"
cd "$sim"
/home/tangyuxin/miniconda3/envs/RoboDojo/bin/python -u "$trial/validation/cotracker-grasp/collect_sim.py" \
 --episode /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-simple-20261202/outputs/completion-evidence-300/wood-s0/wood-s0/simple \
 --out "$trial/outputs/new-sim" --repo "$trial" --headless --enable_cameras --device cuda:0 \
 --kit_args '--/renderer/activeGpu=1 --/renderer/multiGpu/enabled=false --/physics/cudaDevice=0' > "$trial/outputs/collect.log" 2>&1
cd "$trial"
"$TRANSFER_PYTHON" validation/cotracker-grasp/label_sim.py --root "$trial/outputs/new-sim" > "$trial/outputs/new-labels.log"
"$TRANSFER_PYTHON" validation/cotracker-grasp/evaluate_samples.py \
 --dataset "$trial/outputs/new-sim" \
 --checkpoint /home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/weights/cotracker/scaled_online.pth \
 --device cuda --out "$trial/outputs/new-comparison.json" > "$trial/outputs/new-compare.log" 2>&1
"$TRANSFER_PYTHON" validation/cotracker-grasp/evaluate_samples.py \
 --dataset /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/cotracker-samples/dataset \
 --checkpoint /home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/weights/cotracker/scaled_online.pth \
 --device cuda --out "$trial/outputs/archive-comparison.json" > "$trial/outputs/compare.log" 2>&1
