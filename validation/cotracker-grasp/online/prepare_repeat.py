"""Repeat the frozen candidate with another model seed and identical scene seed."""
import argparse,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--model-seed',type=int,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
for name in ('source','validation'):shutil.copytree(a.source/name,a.out/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','results','outputs'))
for name in ('cases.json','runtime-budgets.json'):shutil.copy2(a.source/name,a.out/name)
f=a.out/'validation/perception-loop/compare_versions.py';s=f.read_text();anchor='model_seed = 1700+a.eval_seed';assert s.count(anchor)==1
s=s.replace(anchor,f'model_seed = {a.model_seed}',1);f.write_text(s)
(a.out/'completion-protocol.json').write_text(json.dumps(dict(reference=str(a.source),scope='Repeat candidate with another model seed; scene eval seed remains zero.',model_seed=a.model_seed,budget_s=900),indent=2))
