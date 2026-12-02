"""Clone the valid frozen study; isolate public-setup diagnostics from reset runs."""
import argparse,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
for name in ('source','validation'):shutil.copytree(a.source/name,a.out/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','results','outputs'))
shutil.copy2(Path(__file__).with_name('pregrasp_fixture.py'),a.out/'validation/perception-loop/pregrasp_fixture.py')
f=a.out/'validation/perception-loop/paired.py';s=f.read_text();anchor='    install_local_instruction()\n';assert s.count(anchor)==1
s=s.replace(anchor,anchor+'    import pregrasp_fixture\n    pregrasp_fixture.install()\n',1);f.write_text(s)
# Prefix only the scorer's in-memory call list, preserving original policy logs.
for name in ('score_official.py','grasp_only.py'):
 f=a.out/'validation/interaction-recovery'/name;s=f.read_text();anchor='    calls = records(folder / "calls.jsonl")\n';assert s.count(anchor)==1
 s=s.replace(anchor,anchor+'    fixture = folder / "fixture-calls.json"\n    if fixture.exists():\n        calls = json.loads(fixture.read_text()) + calls\n',1);f.write_text(s)
cases={'wood':['stack_blocks',46,300,'The left gripper is open and already above the wooden block with light grain texture after a common public pregrasp setup. It is not touching the block yet. From the current RGB and robot state, locate that block, descend to a suitable contact pose, use one explicit set_gripper(CLOSE), then lift it about 6 cm without changing XY or orientation. Verify that the same block follows the gripper, report the result and finish. This task ends after that one grasp and short lift; do not reset, return home, place, insert, release, or attempt another grasp.']}
(a.out/'cases.json').write_text(json.dumps(cases,indent=2))
(a.out/'fixture-protocol.json').write_text(json.dumps(dict(scope='Model-led PoS contact, short lift, verification and finish from a public pregrasp state. Not standard-reset task success.',reference=str(a.source),budget_s=300,control='LK auto view',treatment='CoTracker3 auto view',setup_truth_access=False),indent=2))
