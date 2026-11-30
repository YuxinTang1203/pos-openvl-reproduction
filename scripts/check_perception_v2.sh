#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Select an existing environment and add OpenVL/pycocotools locations to PYTHONPATH
# when they are not installed in that environment.
export PYTHONPATH="$PWD/source/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYRUA_PYTHON:-python}" -m pytest -q   source/tests/test_perception_belief.py   source/tests/test_perception_belief_install.py   source/tests/test_interaction_loop.py   source/tests/test_interaction_recovery.py   source/tests/test_scene_adaptation.py   source/tests/test_precision_execution.py   source/tests/test_placed_geometry.py   source/tests/test_outcome_verification.py   source/tests/test_identity3d.py   source/tests/test_v17_ablation.py   source/tests/test_fusion_v17.py
