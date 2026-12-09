#!/bin/bash
set -euo pipefail
source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-transfer-20261202/outputs/transfer-study/remote_env.sh
set -a
source /home/hdd/tangyuxin/projects/PyRUA-Lean/.env.local
source /home/hdd/tangyuxin/projects/PyRUA-Lean/runs/robodojo-codex/gateway.env
set +a
unset https_proxy http_proxy ALL_PROXY all_proxy HTTPS_PROXY HTTP_PROXY
cd /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-simple-20261202
export PYTHONPATH="$PWD/source/src:$PYTHONPATH"
export PATH="$(dirname "$TRANSFER_PYTHON"):$PATH"
export NO_PROXY='*' no_proxy='*'
export PYRUALEAN_MODEL=qwen3.8-flash
export PYRUALEAN_BASE_URL="${OPENAI_BASE_URL%/}"
[[ "$PYRUALEAN_BASE_URL" == */v1 ]] || export PYRUALEAN_BASE_URL="$PYRUALEAN_BASE_URL/v1"
export SAM3_CHECKPOINT_PATH=/home/hdd/tangyuxin/projects/model-weights/sam3.pt
"$TRANSFER_PYTHON" - <<'PY'
import json, os, time, urllib.request, urllib.error
req = urllib.request.Request(os.environ['PYRUALEAN_BASE_URL']+'/chat/completions',
    data=json.dumps(dict(model=os.environ['PYRUALEAN_MODEL'], messages=[dict(role='user', content='Reply OK')],
                         max_tokens=8, seed=1700, temperature=0)).encode(),
    headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['OPENAI_API_KEY']})
for attempt in range(3):
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            print('Model preflight HTTP', r.status, flush=True)
        break
    except urllib.error.HTTPError as exc:
        if exc.code not in (429, 502, 503, 504) or attempt == 2:
            raise
        print('Model preflight retry after HTTP', exc.code, flush=True)
        time.sleep(10)
PY
compare_run="${1:-episode-compare-r3}"
if (( $# )); then shift; fi
exec "$TRANSFER_PYTHON" -u validation/perception-loop/compare_versions.py \
  --out "$PWD/outputs/$compare_run" \
  --prior-source /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-generic-20261202/source \
  --config /home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-perception-paired-20261202/outputs/paired-r2/config-migrated.json \
  --source /home/hdd/tangyuxin/projects/RoboDojo \
  --assets "$study/dino-assets" --authorization "$PWD/outputs/authorization.json" "$@"
