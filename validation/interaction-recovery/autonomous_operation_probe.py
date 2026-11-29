"""Bounded local goals with the real PoS/OpenVL planner, no scripted grasp/constraint."""
import argparse
import hashlib
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

if os.environ.get('PYRUA_INTERACTION_SOURCE'):
    sys.path.insert(0,os.environ['PYRUA_INTERACTION_SOURCE'])

from run_official import REPO, prepare, read, run, write

GOALS = {
    'occluded': 'Pick up the wooden block with light grain texture using the left arm. Lift it about 6 cm, verify it is the same block, then stop while holding it. Do not place or stack it.',
    'clearance': 'Place the wooden block with light grain texture on the tabletop immediately in front of the purple block (toward negative world Y), with aligned centers in X and about 3 mm between their facing surfaces. Keep the purple block in its original position. Release the wooden block, withdraw the fingers, verify the relation and stop. Do not stack or manipulate other objects.',
}


def policy():
    from pyrualean import play
    from pyrualean.openai_runtime import run_openai_agent
    from pyrualean.hosts import robodojo_tools as tools
    from pyrualean.arms import _to_png

    def agent(prompt, images, kit, *, out_dir, **options):
        out = Path(out_dir)
        protocol = read(out.parents[1] / 'protocol.json')
        goal = GOALS[protocol['case']]
        # Expose the same LOCAL instruction through both planner context and
        # robo.task/state. Leave the official simulator and scorer unchanged.
        state_from_envelope = kit.robo._state_from_envelope
        kit.robo._state_from_envelope = lambda envelope: replace(state_from_envelope(envelope),task=goal)
        if kit.robo._last_state is not None:
            kit.robo._last_state = replace(kit.robo._last_state,task=goal)
        # Only scenario setup uses a fixed pose; the planner receives no metric
        # target, candidate number, contact pixel, protected face or motion code.
        xyz = protocol['initial_xyz']
        kit.execute_tool('python', {'code': f"print(robo.move_to({xyz!r}, arm='left', pitch=90, yaw={protocol['initial_yaw']}, path='auto'))",
                                    'step': {'goal':'task-root', 'phase':'observe'}})
        if protocol.get('start_held'):
            # Reproduce the old grasp as a fixture prefix. Only the subsequent
            # constraint recognition/continuation is evaluated in this case.
            prefix = (
                "_fixture_object=robo.locate('the wooden block with light grain texture',camera='cam_left_wrist')\n"
                "_fixture_grasp=[_fixture_object.center_xyz[0],_fixture_object.center_xyz[1],max(.780,_fixture_object.center_xyz[2])]\n"
                "assert robo.move_to(_fixture_grasp,arm='left',pitch=90,yaw=-90,path='line').reached\n"
                "robo.set_gripper('left',robo.CLOSE)\n"
                "_fixture_h=robo.state().left\n_fixture_up=list(_fixture_h.tcp_pos)\n_fixture_up[2]+=.06\n"
                "assert robo.move_to(_fixture_up,arm='left',gripper=robo.CLOSE,pitch=_fixture_h.pitch,yaw=_fixture_h.yaw,roll=_fixture_h.roll,path='line').reached\n")
            setup=kit.execute_tool('python',{'code':prefix,'step':{'goal':'task-root','phase':'grasp'}})
            write(out/'held-prefix.json',setup.result)
            if setup.result.get('exception') or setup.result.get('error'):
                return {'status':'error','returncode':2,'reason':'held_fixture_failed'}
            for name in list(kit._globals):
                if name.startswith('_fixture_'): kit._globals.pop(name)
        h = kit.general_harness
        old_task = h.task
        h.task = goal
        for obligation in h.belief['achievement']:
            obligation['target'] = goal[:240]
        prompt = prompt.replace(old_task, goal)
        prompt += ('\n# Local evaluation scope\n' + goal +
                   '\nThis is a bounded local operation, not the official full-task goal. '
                   'Choose the instance, contact and next-operation constraints yourself from RGB and public tools. '
                   'Stop once this local goal is reached. finish reports completion of this local goal only; '
                   'the full official task is deliberately not requested and its scorer is separate. Describe failures honestly.')
        images = []
        obs = tools._obs(kit.robo._backend.toolkit._primitives)
        for camera, image in obs['vision'].items():
            path = out / f'local-initial-{camera}.png'
            path.write_bytes(_to_png(image['color']))
            images.append(path)
        (out/'local-prompt.txt').write_text(prompt)
        options['auxiliary_stage_budget_s'] = 30.
        options['auxiliary_round_budget_s'] = 60.
        result = run_openai_agent(prompt, images, kit, out_dir=out, **options)
        memory = getattr(kit.robo._backend.toolkit._primitives, 'instance_geometry', None)
        if memory is not None:
            def plain(x):
                if isinstance(x, dict): return {k:plain(v) for k,v in x.items() if k!='surface'}
                if isinstance(x, (list,tuple)): return [plain(v) for v in x]
                return x.tolist() if hasattr(x,'tolist') else x
            write(out/'final-instance-state.json', plain(memory.records))
        return result

    play.run_openai_agent = agent
    return play.main()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=GOALS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', type=Path, default=REPO/'outputs/operation-assistance-v1/config-assisted.json')
    p.add_argument('--start-held',action='store_true',help='Evaluate continuation from the original fixed grasp prefix')
    a = p.parse_args()
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write(root/'source-sha256.json',{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted((REPO/'source/src/pyrualean').rglob('*.py'))})
    write(root/f'config-{a.case}.json',read(a.config))
    if a.start_held and a.case!='clearance': p.error('--start-held is a continuation fixture')
    write(root/'protocol.json',dict(case=a.case, layout=46, goal=GOALS[a.case],start_held=a.start_held,
        initial_xyz=[-.2985,-.2159,.89] if a.case=='occluded' else [-.3835,-.1409,.902],
        initial_yaw=0 if a.case=='occluded' else -90, max_turns=20, budget_s=600,
        auxiliary_stage_budget_s=30,auxiliary_round_budget_s=60,
        supplied=('Original grasp prefix and local instruction; no contact region or continuation constraints' if a.start_held
                  else 'Local instruction and initial robot pose only; all subsequent actions use real model outputs'),
        truth='Separate evaluator only', full_task=False))
    run('stack_blocks',46,a.case,root=root,prepare=prepare,
        entry=[str(Path(__file__).resolve()),'--policy'],max_turns=20,budget_s=600)
    return 0


if __name__=='__main__':
    if '--policy' in sys.argv:
        sys.argv.remove('--policy')
        raise SystemExit(policy())
    raise SystemExit(main())
