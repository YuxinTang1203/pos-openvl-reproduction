"""Replay RGB lift identity on archived robot states; evaluator positions are never used."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from replay_lift_pose import rgb_at
from score_official import records
from pyrualean.hosts import robodojo_kinematics as kin, robodojo_tools as tools
from pyrualean.hosts.sam3_service import RemoteSam3
from pyrualean import sam3_grasp, lift_tracking
root=Path(__file__).resolve().parents[2]
p=root/'outputs/generic-interaction-loop-r15/placement-0/stack_blocks-46/local'
frames={r['step']:r for r in records(p/'bench/native-feedback-truth.jsonl')}
report=[r for r in records(p/'observation_phases/events.jsonl') if r.get('type')=='interaction_perception'][-1]
measurement=next(r['report'] for r in records(p/'observation_phases/events.jsonl') if r.get('type')=='scene_adaptation' and r['report'].get('status')=='measured')
video=next((p/'bench/eval_result').rglob('*_cam_left_wrist_*.mp4'))
observations=[]
for step in [report['preclose_native_step'], *range(109, report['after_native_step']+1)]:
 state={}
 for arm in kin.ARMS:
  joints=frames[step]['joints'][arm];f=kin.fk(arm,joints)
  state[f'{arm}_ee_joint_state'] = (1. if step == report['preclose_native_step'] or arm == 'right' else .253)
  state[f'{arm}_arm_joint_state']=joints;state[f'{arm}_ee_pose']=[*f[:3,3],*kin.quat_wxyz(f[:3,:3])]
 observations.append({'state':state,'vision':{'cam_left_wrist':{'color':rgb_at(video,step)}}})
primitives=SimpleNamespace(sam3_client=RemoteSam3('http://127.0.0.1:47821',timeout_s=30))
view,masks,robot=sam3_grasp.observe(primitives,observations[0],'cam_left_wrist',report['target'])
r,c,_=view.project(report['anchor_xyz_m']);choices=[m for m in masks if m[int(r),int(c)]]
if len(choices)!=1:raise RuntimeError('Offline initial binding is ambiguous')
rows,cols=np.nonzero(choices[0]);xy,valid=view.on_plane(rows,cols,measurement['surface_z_m'])
target=sam3_grasp.GraspTarget(report['target'],'cam_left_wrist',report['source_step'],tuple(report['anchor_xyz_m']),measurement['surface_z_m'],np.column_stack((xy[valid],np.full(valid.sum(),measurement['surface_z_m']))))
result=lift_tracking.selected_motion(primitives,target,'left',observations)
output=root/'outputs/placed-audit/regrasp-identity-replay.json';output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
