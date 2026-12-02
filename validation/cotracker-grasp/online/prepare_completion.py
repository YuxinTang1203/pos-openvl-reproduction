"""Isolated candidate for coherent completion inputs and existing model repair."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--patch',type=Path,required=True);p.add_argument('--helper',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
for name in ('source','validation'):
 shutil.copytree(a.source/name,a.out/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','results','outputs'))
subprocess.run(['patch','--dry-run','--forward','--batch','-p1','-i',str(a.patch)],cwd=a.out,check=True)
subprocess.run(['patch','--forward','--batch','-p1','-i',str(a.patch)],cwd=a.out,check=True)
f=a.out/'source/src/pyrualean/interaction_recovery.py'
s=f.read_text();anchor='        perceived = self.perception.take_reports()\n';assert s.count(anchor)==1
s=s.replace(anchor,anchor+"        if perceived and os.environ.get('PYRUA_COHERENT_COMPLETION') == '1':\n            from .completion_evidence import motion_receipts\n            result.result = {'interaction_evidence': motion_receipts(perceived), **result.result}\n",1)
if 'import os\n' not in s:s=s.replace('from functools import wraps\n','from functools import wraps\nimport os\n',1)
f.write_text(s)
shutil.copy2(a.helper,a.out/'source/src/pyrualean/completion_evidence.py')
f=a.out/'validation/perception-loop/paired.py';s=f.read_text();anchor='    import pyrualean.pos_harness as loaded_pos\n';assert s.count(anchor)==1
s=s.replace(anchor,'''    import pyrualean.progress_harness as loaded_progress
    import pyrualean.completion_evidence as loaded_completion
    expected_completion=Path(os.environ['PYRUA_INTERACTION_SOURCE']).resolve()
    assert expected_completion in Path(loaded_progress.__file__).resolve().parents
    assert os.environ.get('PYRUA_COHERENT_COMPLETION')=='1'
    completion_dest=Path(sys.argv[sys.argv.index('--out')+1])
    write(completion_dest/'loaded-completion.json',dict(enabled=True,
      progress_sha256=hashlib.sha256(Path(loaded_progress.__file__).read_bytes()).hexdigest(),
      helper_sha256=hashlib.sha256(Path(loaded_completion.__file__).read_bytes()).hexdigest()))
'''+anchor,1);f.write_text(s)
shutil.copy2(a.source/'cases.json',a.out/'cases.json')
(a.out/'runtime-budgets.json').write_text(json.dumps(dict(auxiliary_stage_budget_s=30,
 auxiliary_round_budget_s=120,auxiliary_budget_s=180,planner_reserve_s=30),indent=2))
(a.out/'completion-protocol.json').write_text(json.dumps(dict(reference=str(a.source),scope='Candidate validation, model-led public pregrasp grasp-only probe; not paired success-rate evidence.',budget_s=900,coherent_completion=True,camera_retention=True,automatic_gap_deletion=False,extra_model_roles=False,helper_sha256=hashlib.sha256(a.helper.read_bytes()).hexdigest()),indent=2))
