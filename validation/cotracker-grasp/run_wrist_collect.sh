#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
trial=/home/hdd/tangyuxin/projects/PyRUA-Lean/work/cotracker-grasp-20261202
sim=/home/hdd/tangyuxin/projects/RoboDojo
export PYTHONPATH="$trial/source/src:$sim:$sim/src:$sim/XPolicyLab:$PYTHONPATH"
export OMNI_KIT_ACCEPT_EULA=YES
cd "$sim"
/home/tangyuxin/miniconda3/envs/RoboDojo/bin/python -u "$trial/validation/cotracker-grasp/collect_sim.py" \
 --episode /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-simple-20261202/outputs/completion-evidence-300/wood-s0/wood-s0/simple \
 --out "$trial/outputs/wrist-sim-r2" --repo "$trial" --multi-view --headless --enable_cameras --device cuda:0 \
 --kit_args '--/renderer/activeGpu=4 --/renderer/multiGpu/enabled=false --/physics/cudaDevice=0 --/app/updateOrder/checkForHydraRenderComplete=1000 --/app/renderer/waitIdle=true --/app/hydraEngine/waitIdle=true' > "$trial/outputs/wrist-collect-r2.log" 2>&1
cd "$trial"
"$TRANSFER_PYTHON" validation/cotracker-grasp/label_sim.py --root outputs/wrist-sim-r2 > outputs/wrist-labels.log
