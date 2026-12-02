"""Separate prompt diagnostic: a per-camera unknown is not an all-camera veto."""
import argparse,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
for name in ('source','validation'):
 shutil.copytree(a.source/name,a.out/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','results','outputs'))
cases=json.loads((a.source/'cases.json').read_text())
for case in cases.values():
 case[3]+=' Evidence can come from any current camera that resolves the selected instance. An occluded or out-of-view camera does not by itself contradict a clear same-instance observation in another camera. Check actual conflicting evidence if present. Review the original task obligations using the delivered observations, then call finish with the supported status; do not add a requirement that every camera must see the object.'
(a.out/'cases.json').write_text(json.dumps(cases,indent=2))
(a.out/'prompt-protocol.json').write_text(json.dumps(dict(reference=str(a.source),scope='Single-backend camera-scope instruction diagnostic, not LK versus CoTracker3 accuracy.',source_runtime_changed=False,setup='Same public pregrasp fixture',budget_s=300),indent=2))
