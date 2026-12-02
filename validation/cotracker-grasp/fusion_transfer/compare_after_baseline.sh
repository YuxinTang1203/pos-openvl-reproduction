#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
    stack_blocks) layout=0; modes=(tracker tracker_dino) ;;
    insert_tubes) layout=54; modes=(tracker_dino tracker) ;;
    *) exit 2 ;;
esac
case_dir="runs/$1-l$layout"
while [[ ! -f "$case_dir/fusion/scored.json" ]]; do sleep 20; done
python3 - "$case_dir/fusion/scored.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    assert json.load(stream)['valid'], 'The baseline did not produce a valid official result'
PY
for mode in "${modes[@]}"; do
    bash launch.sh dispatch "$1" "$mode" --uuid "$2"
done
