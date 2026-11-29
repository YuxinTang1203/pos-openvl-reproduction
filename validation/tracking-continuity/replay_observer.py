"""Exercise the observation-only wrapper on recorded positive/negative actions.

The fake executor only advances through existing RGB and robot states. It does
not command a simulator. Object truth is not exposed to the observer.
"""
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import argparse
import numpy as np
from replay import ROOT,frames_for,original_target,records
from pyrualean.interaction_perception import InteractionPerception,PerceptionFeedback
from pyrualean.hosts import robodojo_kinematics as kin,robodojo_tools as tools
from pyrualean.hosts.sam3_service import RemoteSam3
from pyrualean.arms import ArmResult


def replay(row):
    report,_,_,observation=frames_for(row);target=original_target(row,report);arm=report['arm']
    start=report['preclose_native_step'];end=report['after_native_step'];cursor=0;close_end=None
    for call in records(Path(row['episode'])/'calls.jsonl'):
        before=cursor;cursor+=call.get('env_steps') or 0
        if before==start and call['tool']=='grip' and call['kwargs'].get('arm')==arm and call['kwargs'].get('gripper')==1:
            close_end=cursor;break
    if close_end is None:raise ValueError('No recorded closure')
    current={'step':start,'obs':observation(start)};calls=[];events=[]
    primitives=SimpleNamespace(sam3_client=RemoteSam3('http://127.0.0.1:47821',timeout_s=60),
        env=SimpleNamespace(get_status=lambda:{'step':current['step']},get_obs=lambda:current['obs']))
    def hand(side):
        state=tools._shown(current['obs']);pose=kin.fk(side,state[f'{side}_arm_joint_state'])
        return SimpleNamespace(tcp_pos=kin.tcp(pose),eef_quat=kin.quat_wxyz(pose[:3,:3]),
                               gripper=state[f'{side}_ee_joint_state'])
    def advance(stop):
        for step in range(current['step']+1,stop+1):
            current.update(step=step,obs=observation(step))
            callback=getattr(primitives,'contact_frame',None)
            if callback is not None:callback(current['obs'])
    def grip(arm,gripper):
        calls.append(('close',arm,gripper));advance(close_end)
        return SimpleNamespace(steps_used=close_end-start,holding=report['gripper_holding'],truncated=False)
    def move(xyz,arm,gripper=0):
        calls.append(('lift',arm,gripper));advance(end)
        return SimpleNamespace(steps_used=end-close_end,truncated=False)
    robo=SimpleNamespace(CLOSE=1,OPEN=-1,state=lambda:SimpleNamespace(arm=hand),set_gripper=grip,move_to=move)
    sensor=InteractionPerception.__new__(InteractionPerception)
    sensor.robo=robo;sensor.primitives=primitives;sensor.phases=SimpleNamespace(event=lambda kind,**data:events.append(data))
    sensor.targets=deque([(target,observation(target.step))],maxlen=8)
    sensor.commands={};sensor.closed={};sensor.closure_frames={};sensor.carried={};sensor.reports=[];sensor.active_view=None
    observer=PerceptionFeedback.__new__(PerceptionFeedback);observer.perception=sensor;observer.running=False;observer.latest=None
    observer.instrument(robo,'set_gripper');observer.instrument(robo,'move_to')
    def cell(code):
        robo.set_gripper(arm,1);robo.move_to([0,0,0],arm,0)
        return ArmResult({})
    result=observer.execute(cell,'recorded close and lift')
    assert calls==[('close',arm,1),('lift',arm,0)]
    assert result.result == {}, 'Shadow reports must not reach the execution model'
    return dict(case=row['name'],calls=calls,reports=observer.latest or [],
                original_status=report['status'],scope='recorded action observations; frozen selected target; no live robot actions')


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);args=cli.parse_args()
    rows=[]
    for row in json.loads((ROOT/'outputs/identity3d-offline-v1/manifest.json').read_text()):
        if row['name'] not in ('regrasp_success','empty','wrong','tube_unknown_right'):continue
        result=replay(row);rows.append(result);print(row['name'],[r.get('status') for r in result['reports']],flush=True)
        args.out.parent.mkdir(exist_ok=True,parents=True);args.out.write_text(json.dumps(rows,indent=2)+'\n')
    for result in rows:
        if result['case'] in ('empty','wrong'):
            assert result['reports'] and all(r['status']!='confirmed' for r in result['reports']), result['case']
