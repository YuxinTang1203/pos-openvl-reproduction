"""Public fixed pregrasp fixture; no hidden object pose is read by the policy."""
from dataclasses import replace
import json,shutil,time
from pathlib import Path


def install():
    from pyrualean.hosts import xpolicylab_robodojo_rgb as host
    from pyrualean.hosts import xpolicylab_robodojo as base
    original=host.dump_card
    def card(toolkit,cell,out_dir):
        if cell.task!='stack_blocks' or cell.seed!=46:raise ValueError('Fixture is only defined for the recorded wood layout')
        started=time.monotonic();calls=[]
        # These are published RGB-guided commands from the earlier successful
        # rollout. They are common setup for both backends, not a policy result.
        for i,xyz in enumerate(([-.3828,-.1409,.8831],[-.3836,-.1409,.8551])):
            before=int(toolkit._status()['step'])
            kwargs=dict(xyz=xyz,arm='left',pitch=90.,yaw=0.,roll=0.,gripper=-1,path='line')
            receipt=toolkit.execute_tool('move_pose',kwargs)
            summary=receipt['log']['result'];after=int(toolkit._status()['step'])
            if not summary.get('reached'):raise RuntimeError('Public pregrasp setup could not reach its pose')
            calls.append(dict(index=-2+i,tool='move_pose',kwargs=kwargs,summary=summary,ok=True,
                              error=None,stateful=True,env_steps=after-before,origin='public_fixture_setup'))
        out_dir=Path(out_dir)
        (out_dir/'fixture-calls.json').write_text(json.dumps(calls,indent=2))
        (out_dir/'fixture-setup.json').write_text(json.dumps(dict(native_steps=sum(c['env_steps'] for c in calls),
            wall_s=time.monotonic()-started,scope='Recorded public pregrasp commands, common to both backends; not model-generated.'),indent=2))
        result=original(toolkit,cell,out_dir)
        raw=toolkit.state.records[-1]['state'];facts=dict(result.facts)
        for side in ('left','right'):
            hand=base._arm_state(raw,side)
            facts[f'{side} arm initial grasp point [x, y, z]']=f'{base._fmt(hand.tcp_pos)} m'
            facts[f'{side} gripper initial pitch / yaw / roll']=f'{hand.pitch:.1f} / {hand.yaw:.1f} / {hand.roll:.1f} deg'
            facts[f'{side} gripper opening']=f'{base._opening(raw.get(side+"_ee_joint_state")):.2f} (1 = open, 0 = closed)'
        facts['public fixture native simulation steps (not image-history indices)']=str(sum(c['env_steps'] for c in calls))
        facts['current image-history index for robo.image(step=...)']=str(len(toolkit.state.records)-1)
        for camera,target in result.images.items():
            shutil.copyfile(toolkit.state.artifact_path(f'{camera}.png',step=-1),target)
        result=replace(result,facts=facts)
        (out_dir/'card.json').write_text(result.to_json()+'\n')
        return result
    host.dump_card=card
