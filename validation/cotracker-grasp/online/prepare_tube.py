"""Unpaired standard-reset tube extension, without the wood pregrasp fixture."""
import argparse,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--authorization',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
for name in ('source','validation'):shutil.copytree(a.source/name,a.out/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','results','outputs'))
f=a.out/'validation/perception-loop/paired.py';s=f.read_text();anchor='    import pregrasp_fixture\n    pregrasp_fixture.install()\n';assert s.count(anchor)==1;f.write_text(s.replace(anchor,'',1))
shutil.copy2(a.source/'runtime-budgets.json',a.out/'runtime-budgets.json')
cases=json.loads(a.cases.read_text());(a.out/'cases.json').write_text(json.dumps(dict(tube=cases['tube']),indent=2))
auth=json.loads(a.authorization.read_text());uuid='GPU-8243dcba-720a-499e-5ddf-a53cbb512d70';assert uuid in auth['released_uuids'];auth['released_uuids']=[uuid]
(a.out/'authorization-gpu5.json').write_text(json.dumps(auth,indent=2))
(a.out/'completion-protocol.json').write_text(json.dumps(dict(reference=str(a.source),scope='Standard-reset model-led tube grasp-only extension; no wood fixture, not full insertion task.',budget_s=900),indent=2))
