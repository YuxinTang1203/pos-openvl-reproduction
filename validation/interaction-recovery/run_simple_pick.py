"""Live local pickup with the original executor and observation-only identity feedback."""
import os,sys,json,hashlib,shutil,argparse
from pathlib import Path
if os.environ.get('PYRUA_INTERACTION_SOURCE'):
    sys.path.insert(0,os.environ['PYRUA_INTERACTION_SOURCE'])
from run_official import REPO,prepare,run,write
from run_local_loop import install_local_instruction

CASES={
    'tube54':('insert_tubes',54,
        'Select one white tube with an orange cap from the current RGB image. Localize that instance, '
        'grasp it with the original execution APIs, and lift it at least 5 cm. '
        'Use interaction_perception feedback to verify that the same selected tube was lifted. '
        'Stop immediately after this single verified lift. Do not insert, place, or perform the full task.'),
    'pickup23':('general_pickup',23,
        'Pick up the golden waffle cookie by more than 10 cm relative to its initial height. '
        'Identify and localize it from current RGB; verify that the same requested object is held. '
        'Keep it held and stop after this single verified pickup.'),
    'stack46':('stack_blocks',46,
        'Pick up the wooden block with light grain texture and place it centered on the purple block. '
        'Identify and localize both from current RGB. Release, withdraw, and verify that the wooden block '
        'remains stably supported on the purple block. Stop after this one placement; do not stack the third block.')}


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--case',choices=CASES,default='tube54');args=cli.parse_args()
    root=args.out.resolve();root.mkdir(parents=True,exist_ok=False)
    config=json.loads((REPO/'source/integrations/migrations/general_harness/ablation_fusion_perception.json').read_text())
    from pyrualean.ablation_v17 import validate_options
    validate_options(config)
    write(root/'config-simple.json',config)
    hashes={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (REPO/'source/src/pyrualean').rglob('*.py')}
    shutil.copytree(REPO/'source/src/pyrualean',root/'source_snapshot/pyrualean',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(REPO/'source/integrations',root/'source_snapshot/integrations',ignore=shutil.ignore_patterns('__pycache__'))
    os.environ['PYRUA_INTERACTION_SOURCE']=str(root/'source_snapshot')
    task,layout,instruction=CASES[args.case]
    os.environ['PYRUA_LOCAL_INSTRUCTION']=instruction
    write(root/'protocol.json',dict(config=config,source_sha256=hashes,task=task,layout=layout,budget_s=300,max_turns=36,
                                  instruction=instruction,model=os.environ.get('PYRUALEAN_MODEL'),
                                  policy='original OpenVL + PoS executor; perception observes only'))
    run(task,layout,'simple',root=root,prepare=prepare,budget_s=300,max_turns=36,
        entry=[str(Path(__file__).resolve()),'--policy'])
    result=root/f'{task}-{layout}/simple/result.json'
    data=json.loads(result.read_text()) if result.exists() else {}
    print({k:data.get(k) for k in ('status','finish','env_steps','policy_wall_s','total_wall_s')},flush=True)


if __name__=='__main__':
    if '--policy' in sys.argv:
        sys.argv.remove('--policy');install_local_instruction()
        from pyrualean import play
        raise SystemExit(play.main())
    main()
