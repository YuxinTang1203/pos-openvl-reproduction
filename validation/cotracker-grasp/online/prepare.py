"""Freeze current PoS baseline, apply only tracking changes, pin online runner."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--patch',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
def hashes(root):return {str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(root.rglob('*.py'))}
before=hashes(a.baseline/'source')
shutil.copytree(a.baseline/'source',a.out/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
if hashes(a.baseline/'source')!=before or hashes(a.out/'source')!=before:raise RuntimeError('Baseline changed while freezing')
for name in ('perception-loop','interaction-recovery','failure-replay','pretrained-transfer','transfer-study'):
 shutil.copytree(a.baseline/'validation'/name,a.out/'validation'/name,
  ignore=shutil.ignore_patterns('results','outputs','__pycache__','*.pyc','*.npz','*.mp4'))
subprocess.run(['patch','--dry-run','--forward','--batch','-p1','-i',str(a.patch)],cwd=a.out,check=True)
subprocess.run(['patch','--forward','--batch','-p1','-i',str(a.patch)],cwd=a.out,check=True)
assert 'choose_preclose_view' in (a.out/'source/src/pyrualean/lift_tracking.py').read_text()
assert (a.out/'source/src/pyrualean/cotracker_tracking.py').is_file()
assert hashes(a.out/'source') != before, 'No runtime code was changed'
runner=a.out/'validation/perception-loop/compare_versions.py';s=runner.read_text()
anchor="            cmd = [sys.executable, '-u', str(ROOT/'validation/perception-loop/paired.py'), '--policy',"
assert s.count(anchor)==1
s=s.replace(anchor,"""            env.update(PYRUA_LIFT_VIEW='auto', PYRUA_PRECLOSE_SEEDING='1',
                PYRUA_LIFT_TRACKER='lk' if mode == 'prior' else 'cotracker3',
                PYRUA_COTRACKER_DEVICE='cuda',
                PYRUA_COTRACKER_CHECKPOINT='/home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/weights/cotracker/scaled_online.pth')
            env['ROBODOJO_KIT_ARGS'] += ' --/app/updateOrder/checkForHydraRenderComplete=1000 --/app/renderer/waitIdle=true --/app/hydraEngine/waitIdle=true'
"""+anchor)
# Score the requested wooden target independently of which instance policy chose.
s=s.replace("label = row['selected_offline'] if a.grasp_target_label == 'selected' else a.grasp_target_label",
 "target_label = 'block_2' if case == 'wood' else a.grasp_target_label\n                label = row['selected_offline'] if target_label == 'selected' else target_label")
runner.write_text(s)
policy=a.out/'validation/perception-loop/paired.py'
t=policy.read_text()
anchor='def policy():\n'
assert t.count(anchor)==1
t=t.replace(anchor,'''def policy():
    import pyrualean.lift_tracking as loaded_tracker
    expected=Path(os.environ['PYRUA_INTERACTION_SOURCE']).resolve()
    actual=Path(loaded_tracker.__file__).resolve()
    assert expected in actual.parents, f'Unexpected tracker module: {actual}'
    assert hasattr(loaded_tracker,'choose_preclose_view'), 'Tracking patch missing'
    tracker=os.environ.get('PYRUA_LIFT_TRACKER')
    assert tracker in ('lk','cotracker3') and os.environ.get('PYRUA_LIFT_VIEW')=='auto'
    dest=Path(sys.argv[sys.argv.index('--out')+1])
    write(dest/'loaded-tracker.json',dict(path=str(actual),backend=tracker,auto_view=True,
          sha256=hashlib.sha256(actual.read_bytes()).hexdigest()))
''',1)
policy.write_text(t)
shutil.copy2(a.patch,a.out/'runtime.patch')
(a.out/'source-provenance.json').write_text(json.dumps(dict(baseline=str(a.baseline),baseline_sha256=before,
 patched_sha256=hashes(a.out/'source'),runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest(),
 intervention='Same frozen patched source/config/budgets and automatic views. Only LK vs CoTracker3 environment backend differs.'),indent=2))
cases={
 'wood':['stack_blocks',46,300,'From current RGB, select the wooden block with light grain texture. Locate it and choose a feasible grasp. Use one explicit set_gripper(CLOSE) at contact, then lift the selected object about 6 cm without changing XY or orientation. Observe whether that same object follows the gripper, report the result and finish. This task ends after this one grasp and short lift; do not place, insert, release, or attempt another grasp.'],
 'tube':['insert_tubes',0,300,'From current RGB, select one white tube with an orange cap. Locate it and choose a feasible grasp. Use one explicit set_gripper(CLOSE) at contact, then lift the selected object about 6 cm without changing XY or orientation. Observe whether that same object follows the gripper, report the result and finish. This task ends after this one grasp and short lift; do not place, insert, release, or attempt another grasp.']}
(a.out/'cases.json').write_text(json.dumps(cases,indent=2))
print(a.out,flush=True)
