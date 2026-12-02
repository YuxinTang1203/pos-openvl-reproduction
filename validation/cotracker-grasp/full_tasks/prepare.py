"""Freeze matched full-task LK/CoTracker3 evaluation, without pregrasp setup."""
import argparse,json,shutil,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--authorization',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
shutil.copy2(a.authorization,a.out/'authorization.json')
for name in ('source','validation'):shutil.copytree(a.source/name,a.out/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','results','outputs'))
for name in ('official_score.py','official_instruction.py'):
 shutil.copy2(Path(__file__).with_name(name),a.out/'validation/perception-loop'/name)
f=a.out/'validation/perception-loop/paired.py';s=f.read_text()
anchor='    from run_local_loop import install_local_instruction\n    install_local_instruction()\n    import pregrasp_fixture\n    pregrasp_fixture.install()\n';assert s.count(anchor)==1
s=s.replace(anchor,'    from official_instruction import install\n    install()\n',1);f.write_text(s)
f=a.out/'validation/perception-loop/compare_versions.py';s=f.read_text()
assert s.count('def score_episode(dest, case):')==1
s=s.replace('def score_episode(dest, case):','def local_diagnostics(dest, case):',1)
s=s.replace('def main():','''def score_episode(dest, case):
    from official_score import apply_official_score
    return apply_official_score(local_diagnostics(dest, case), dest, case)


def main():''',1)
anchor="    p.add_argument('--mode', action='append', choices=('prior', 'simple'))";assert s.count(anchor)==1
s=s.replace(anchor,anchor+"\n    p.add_argument('--first-mode', choices=('prior','simple'),default='prior')")
s=s.replace("'--max-turns', '36'","'--max-turns', '60'").replace('max_turns=36','max_turns=60')
anchor="('prior','simple') if i == 0 else ('simple','prior')";assert s.count(anchor) in (1,2)
s=s.replace(anchor,"('prior','simple') if a.first_mode == 'prior' else ('simple','prior')")
f.write_text(s)
cases={}
for task,layouts in [('stack_blocks',[46,23]),('insert_tubes',[0,54]),('hang_mugs',[2,0]),('press_by_number',[0,23])]:
 for layout in layouts:cases[f'{task}-l{layout}']=[task,layout,1200,'Original task-card instruction; no local subtask override.']
(a.out/'cases.json').write_text(json.dumps(cases,indent=2))
(a.out/'runtime-budgets.json').write_text(json.dumps(dict(auxiliary_budget_s=240,auxiliary_stage_budget_s=30,auxiliary_round_budget_s=120,planner_reserve_s=30),indent=2))
source_hashes={str(f.relative_to(a.out/'source')):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((a.out/'source').rglob('*.py'))}
(a.out/'suite-protocol.json').write_text(json.dumps(dict(cases=cases,modes=dict(prior='LK',simple='CoTracker3'),
 evaluation_seed=0,model_seed=1700,budget_s=1200,max_turns=60,source_sha256=source_hashes,
 common_flags=dict(coherent_completion=True,retain_camera_evidence=True,auto_preclose_view=True,preclose_seeding=True),
 scope='Matched full original tasks; all objects, task-default native step limits, same original instruction plus common ending note.',
 primary_metric='Official simulator full-task success; local success and model finish are not substitutes.',
 secondary_metric='Post-exit RGB grasp verification confusion/unknown/coverage against evaluator motion; not pointwise tracking accuracy.',
 intervention='Only tracking backend differs. Both variants share frozen production source, completed-review repair, camera selection, model, budgets and layout.',
 pairing='Backend order alternates by case index. Pair stays on one admitted physical GPU.',
 no_oracle='Hidden evaluator files are read only after policy exit.'),indent=2))
print(a.out)
