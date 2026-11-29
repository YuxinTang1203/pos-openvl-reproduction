"""Conditional shape-prior experiment. No action or prompt modifications."""
import json,itertools,time
from pathlib import Path
import numpy as np
from replay_support_relations import ROOT,EPISODES
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.shape_pose import fit_shape_pose
from pyrualean.relation_perception import support_relation
out=ROOT/'outputs/support-relations-offline';rows=[]
# Dimensions come from archived, unoccluded pre-grasp RGB measurements. Discard
# their old center/top_z entirely. This is a conditional cuboid approximation,
# not a generic shape reconstruction or simulator model.
p=ROOT/EPISODES['original'][0]/'openvl_visual'
models={}
for role,n in [('target',3),('reference',4)]:
 r=json.loads((p/f'visual_history_perception_{n}.json').read_text())['result']
 size=np.array([r['length_m'],r['width_m'],r['height_m']])
 models[role]=np.array(list(itertools.product([-1,1],repeat=3)))*size/2
(out/'shape-priors.json').write_text(json.dumps({k:v.tolist() for k,v in models.items()},indent=2)+'\n')
for episode,(relative,steps) in EPISODES.items():
 p=ROOT/relative;states={}
 for f in (p/'openvl_visual').glob('visual_history_state_*.json'):
  v=json.loads(f.read_text()).get('value',{})
  if v.get('step') is not None:states[v['step']]=v
 for step in steps:
  start=time.monotonic();v=states[step];native={}
  for arm in ('left','right'):
   native[arm+'_ee_pose']=[*v[arm]['eef_pos'],*v[arm]['eef_quat']];native[arm+'_arm_joint_state']=v[arm]['joints']
  observations={k:[] for k in models}
  for camera in ('cam_head','cam_left_wrist','cam_right_wrist'):
   own=None if camera=='cam_head' else ('left' if 'left' in camera else 'right')
   view=sight.head_view() if own is None else sight.wrist_view(native[own+'_ee_pose'])
   robot=sight.robot_pixels(view,native,own=own,scale=1.,between=False)
   masks={k:np.load(out/f'{episode}-{step}-{camera}-{k}.npz')['mask'] for k in models}
   for k in models:
    if masks[k].sum()>=16:observations[k].append((view,masks[k],(robot & ~masks[k])|masks['reference' if k=='target' else 'target']))
  geometry={}
  for k,obs in observations.items():
   groups=list(itertools.combinations(obs,2)) if len(obs)>=2 else [obs]
   fits=[fit_shape_pose(list(group),models[k]) for group in groups]
   good=[f for f in fits if f['status']=='measured']
   geometry[k]=max(good,key=lambda f:min(q['iou'] for q in f['view_fit'])) if good else {'status':'unknown','reason':'no_fitting_shape_pose'}
  row={'episode':episode,'step':step,**geometry,'relation':support_relation(geometry['target'],geometry['reference']),'seconds':time.monotonic()-start}
  rows.append(row);(out/'shape-results.json').write_text(json.dumps(rows,indent=2)+'\n');print(episode,step,row['relation'],flush=True)
