"""Offline partial-view tracking and sampled support inference; no truth inputs.

Mechanisms adapted from multi-view region tracking (M3T/ICG) and probabilistic
support analysis (Paus & Asfour). This is NOT either original implementation.
"""
import json,itertools,time
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from replay_support_relations import ROOT,EPISODES
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.shape_pose import fit_shape_pose
from pyrualean.relation_perception import support_relation, fixed_camera_stability

CACHE=ROOT/'outputs/support-relations-offline';OUT=ROOT/'outputs/support-relations-audit'
MODELS={k:np.array(v) for k,v in json.loads((CACHE/'shape-priors.json').read_text()).items()}
N=24




def run():
 OUT.mkdir(exist_ok=True);rng=np.random.default_rng(20261201);rows=[]
 for episode,(relative,steps) in EPISODES.items():
  path=ROOT/relative;states={};native_steps={}
  for f in (path/'openvl_visual').glob('visual_history_state_*.json'):
   r=json.loads(f.read_text());v=r.get('value',{})
   if v.get('step') is not None:states[v['step']]=v;native_steps[v['step']]=r['environment_steps']
  prior={}
  for step in steps:
   start=time.monotonic();state=states[step];native={}
   for arm in ('left','right'):
    native[arm+'_ee_pose']=[*state[arm]['eef_pos'],*state[arm]['eef_quat']];native[arm+'_arm_joint_state']=state[arm]['joints']
   obs={k:[] for k in MODELS};head_masks={}
   for camera in ('cam_head','cam_left_wrist','cam_right_wrist'):
    arm=None if camera=='cam_head' else ('left' if 'left' in camera else 'right')
    view=sight.head_view() if arm is None else sight.wrist_view(native[arm+'_ee_pose'])
    robot=sight.robot_pixels(view,native,own=arm,scale=1.,between=False)
    masks={k:np.load(CACHE/f'{episode}-{step}-{camera}-{k}.npz')['mask'] for k in MODELS}
    if camera=='cam_head':head_masks=masks
    for k in MODELS:
     if masks[k].sum()>=16:obs[k].append((view,masks[k],(robot & ~masks[k])|masks['reference' if k=='target' else 'target']))
   fitted={};selected={};diagnostics={}
   for k,views in obs.items():
    pair_groups=list(itertools.combinations(views,2));single_groups=[(v,) for v in views]
    tried=[];good=[]
    for groups in (pair_groups,single_groups):
     for group in groups:
      f=fit_shape_pose(list(group),MODELS[k],initial_pose=prior.get(k));tried.append(f)
      if f['status']=='measured':good.append((f,list(group)))
     if good:break
    diagnostics[k]=tried
    if good:
     f,group=max(good,key=lambda x:min(q['iou'] for q in x[0]['view_fit']))
     fitted[k]=f;selected[k]=group;prior[k]=np.r_[f['center_xyz_m'],f['rotation_vector']]
    else:fitted[k]={'status':'unknown'}
   samples=[]
   if all(k in selected for k in MODELS):
    for _ in range(N):
     concrete={}
     for k,views in selected.items():
      perturbed=[]
      for view,mask,hidden in views:
       shift=rng.uniform(-1,1,2);matrix=np.float32([[1,0,shift[0]],[0,1,shift[1]]])
       moved=cv2.warpAffine(mask.astype('uint8'),matrix,(mask.shape[1],mask.shape[0]),flags=cv2.INTER_NEAREST).astype(bool)
       perturbed.append((view,moved,hidden))
      size=np.ptp(MODELS[k],axis=0);vertices=MODELS[k]*(1+rng.uniform(-.001,.001,3)/size)
      f=fit_shape_pose(perturbed,vertices,max_nfev=40,initial_pose=prior[k])
      if f['status']=='measured':f['boundary_error_m']=0 # One concrete sampled scene; uncertainty is across samples.
      concrete[k]=f
     samples.append(support_relation(concrete['target'],concrete['reference'])['status'])
   counts={s:samples.count(s) for s in sorted(set(samples))}
   fraction=counts.get('contact_compatible',0)/N
   previous_step=step-1;stable={};released=False;withdrawn=False
   if previous_step in states and native_steps[step]>native_steps[previous_step]:
    before=states[previous_step]
    released=all(state[a]['gripper']>.95 and before[a]['gripper']>.95 for a in ('left','right'))
    current=cv2.cvtColor(cv2.imread(str(path/'steps'/f'{step:04d}'/'cam_head.png')),cv2.COLOR_BGR2RGB)
    previous=cv2.cvtColor(cv2.imread(str(path/'steps'/f'{previous_step:04d}'/'cam_head.png')),cv2.COLOR_BGR2RGB)
    head=sight.head_view()
    stable={k:fixed_camera_stability(current,previous,m,
     float(np.linalg.norm(np.subtract(fitted[k]['center_xyz_m'],head.pos))/min(head.fx,head.fy))
     if fitted[k]['status']=='measured' else None) for k,m in head_masks.items()}
    if fitted['target']['status']=='measured':
     withdrawn=all(np.linalg.norm(np.subtract(state[a]['tcp_pos'],fitted['target']['center_xyz_m']))>.08 for a in ('left','right'))
   confirmed=fraction>=.9 and released and withdrawn and len(stable)==2 and all(s['stable'] for s in stable.values())
   row={'episode':episode,'step':step,'geometry':fitted,'fit_diagnostics':diagnostics,'sample_count':len(samples),'sample_votes':counts,'contact_fraction':fraction,'released':released,'withdrawn':withdrawn,'temporal':stable,'supported':confirmed,'seconds':time.monotonic()-start}
   rows.append(row);(OUT/'sampled-results.json').write_text(json.dumps(rows,indent=2)+'\n');print(episode,step,counts,stable,confirmed,flush=True)
 (OUT/'protocol.json').write_text(json.dumps({'samples':N,'seed':20261201,'mask_translation_px':[-1,1],'dimension_perturbation_m':[-.001,.001],'contact_tolerance_m':.006,'consensus_fraction':.9,'model_scope':'Conditional sampling sensitivity, not calibrated real-world probability. Convex shape proxies from pre-grasp RGB. No evaluator state or task branches.','online_connected':False},indent=2)+'\n')

if __name__=='__main__':run()
