"""Keep the same candidate, clarify TCP checkpoint units in the compact receipt."""
import argparse,hashlib,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--helper',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
for name in ('source','validation'):shutil.copytree(a.source/name,a.out/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','results','outputs'))
for name in ('cases.json','runtime-budgets.json'):shutil.copy2(a.source/name,a.out/name)
shutil.copy2(a.helper,a.out/'source/src/pyrualean/completion_evidence.py')
(a.out/'completion-protocol.json').write_text(json.dumps(dict(reference=str(a.source),scope='Same coherent candidate with explicit TCP checkpoint units; no measurement values or decision thresholds changed.',budget_s=900,helper_sha256=hashlib.sha256(a.helper.read_bytes()).hexdigest()),indent=2))
