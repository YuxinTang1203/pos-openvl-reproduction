"""Replay original selected targets and recorded sensor trajectories, no robot actions."""
import sys,json,argparse,hashlib
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from pycocotools.mask import decode
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'validation/interaction-recovery'))
from replay_lift_pose import rgb_at
from score_official import records
from pyrualean import sam3_grasp as grasp, lift_tracking as tracking
from pyrualean.hosts import robodojo_kinematics as kin, robodojo_tools as tools, robodojo_sight as sight
from pyrualean.hosts.sam3_service import RemoteSam3


def original_target(row, report):
 p=Path(row['episode']);camera='cam_head'
 if row['name'] in ('regrasp_success','empty','wrong'):
  ref=ROOT/'outputs/generic-interaction-loop-r15/placement-0/stack_blocks-46/local'
  es=records(ref/'observation_phases/events.jsonl')
  selected=next(e['report'] for e in es if e.get('type')=='interaction_loop' and e['report']['reason']=='prepared')
  measured=next(e['report'] for e in es if e.get('type')=='scene_adaptation' and e['report'].get('status')=='measured')
  b=selected['binding'];d=json.loads((ref/'openvl_visual'/f"{b['binding_id']}.json").read_text())
  mask=decode({'size':[d['orig_img_h'],d['orig_img_w']],'counts':d['pred_masks'][b['candidate_number']-1]}).astype(bool)
  r,c=np.nonzero(mask);xy,valid=sight.head_view().on_plane(r,c,selected['target_geometry']['top_z_m'])
  surface=np.c_[xy[valid],np.full(valid.sum(),selected['target_geometry']['top_z_m'])]
  joints={e['step']:e['joints'] for e in records(ref/'bench/native-feedback-truth.jsonl')}
  a,z=(kin.fk('left',joints[s]['left']) for s in (23,54))
  surface=(surface-selected['target_geometry']['center_xyz_m'])@(z[:3,:3]@a[:3,:3].T).T+measured['center_xyz_m']
  top=float(surface[:,2].max())
 else:
  call=next(c for c in records(p/'calls.jsonl') if c['tool']=='locate_mask' and c['kwargs'].get('source_step')==report['source_step'] and c['summary'].get('center_xyz') is not None and np.linalg.norm(np.subtract(c['summary']['center_xyz'],report['anchor_xyz_m']))<1e-5)
  mask=decode(call['kwargs']['mask_rle']).astype(bool);camera=call['kwargs']['camera'];top=call['summary']['top_z']
  assert camera=='cam_head'
  r,c=np.nonzero(mask);xy,valid=sight.head_view().on_plane(r,c,top);surface=np.c_[xy[valid],np.full(valid.sum(),top)]
 return grasp.GraspTarget(report['target'],camera,report['source_step'],tuple(report['anchor_xyz_m']),top,surface)


def frames_for(row):
 p=Path(row['episode']);report=[e for e in records(p/'observation_phases/events.jsonl') if e.get('type')=='interaction_perception'][-1]
 # The original point tracker records its frame count; closure-frame capture differed across runs.
 count=(report.get('selected_motion') or {}).get('frames',report['after_native_step']-report['preclose_native_step']+1)
 steps=[report['preclose_native_step'],*range(report['after_native_step']-count+2,report['after_native_step']+1)]
 states={e['step']:e['joints'] for e in records(p/'bench/native-feedback-truth.jsonl')}
 openings={0:dict(left=1.,right=1.)};native=0;current=dict(left=1.,right=1.);snapshot=0;snapshots={0:0}
 for call in records(p/'calls.jsonl'):
  native+=call.get('env_steps') or 0
  if call.get('stateful') and call.get('ok'):
   snapshot+=1;snapshots[native]=snapshot
  if call.get('summary',{}).get('opening') is not None and call['kwargs'].get('arm') in current:
   current={**current,call['kwargs']['arm']:call['summary']['opening']}
   openings[native]=current.copy()
 videos={cam:next((p/'bench/eval_result').rglob(f'*_{cam}_*.mp4')) for cam in ('cam_head','cam_left_wrist','cam_right_wrist')}
 def observation(step):
  state={}
  for arm in kin.ARMS:
   q=states[step][arm];pose=kin.fk(arm,q);state[f'{arm}_arm_joint_state']=q;state[f'{arm}_ee_pose']=[*pose[:3,3],*kin.quat_wxyz(pose[:3,:3])]
   state[f'{arm}_ee_joint_state']=openings[max(s for s in openings if s<=step)][arm]
  vision={}
  for cam,v in videos.items():
   rgb=rgb_at(v,step);path=p/f"steps/{snapshots.get(step,-1):04d}/{cam}.png"
   if path.exists():
    exact=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
    if np.abs(exact.astype(float)-rgb).mean()>8:raise ValueError(f'Lossless/video alignment failed: {path}, native {step}')
    rgb=exact
   vision[cam]={'color':rgb}
  return {'state':state,'vision':vision,'_native_step':step}
 return report,steps,[observation(s) for s in steps],observation


def run(out, baseline=False):
 tracker=tracking
 if baseline:
  import importlib.util
  path=ROOT/'outputs/live-insertion-reconnect-r8/source_snapshot/pyrualean/lift_tracking.py'
  expected=json.loads((ROOT/'outputs/tracking-continuity-v1/freeze.json').read_text())['source/src/pyrualean/lift_tracking.py']
  assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
  spec=importlib.util.spec_from_file_location('pyrualean._tracking_baseline',path);tracker=importlib.util.module_from_spec(spec);spec.loader.exec_module(tracker)
 primitive=SimpleNamespace(sam3_client=RemoteSam3('http://127.0.0.1:47821',timeout_s=60))
 results=[]
 for row in json.loads((ROOT/'outputs/identity3d-offline-v1/manifest.json').read_text()):
  report,steps,observations,observation=frames_for(row);target=original_target(row,report);camera=f"cam_{report['arm']}_wrist"
  view,masks,robot=grasp.observe(primitive,observations[0],camera,target.query)
  raw=grasp.projected_mask(view,target.surface);expected=grasp.expected_region(view,target.surface,robot);clean=grasp.clean_masks(masks,robot)
  r,c,depth=view.project(target.surface);visible=(depth>.02)&(r>=0)&(r<view.shape[0])&(c>=0)&(c<view.shape[1])
  diag=dict(surface_points=len(target.surface),in_frame_fraction=float(visible.mean()),top_z=target.top_z,
            projected_area=None if raw is None else int(raw.sum()),expected_area=None if expected is None else int(expected.sum()),
            mask_areas=[int(m.sum()) for m in masks],clean_areas=[int(m.sum()) for m in clean],
            robot_overlap=[float((m&robot).sum()/m.sum()) for m in masks],
            raw_ious=[grasp.iou(raw,m) if raw is not None else None for m in masks])
  clipped=np.zeros(view.shape,np.uint8)
  if visible.sum()>=3:cv2.fillConvexPoly(clipped,cv2.convexHull(np.rint(np.c_[c[visible],r[visible]]).astype(np.int32)),1)
  diag['visible_hull_ious']=[grasp.iou(clipped.astype(bool)&~robot,m) for m in clean]
  image=observations[0]['vision'][camera]['color'].copy()
  if raw is not None:cv2.drawContours(image,cv2.findContours(raw.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(255,0,0),2)
  for m in masks:cv2.drawContours(image,cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(0,255,0),1)
  cv2.imwrite(str(out/f"{row['name']}-preclose.jpg"),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
  native=0;close_end=report['preclose_native_step']
  for call in records(Path(row['episode'])/'calls.jsonl'):
   before=native;native+=call.get('env_steps') or 0
   if before==report['preclose_native_step'] and call['tool']=='grip' and call['kwargs'].get('arm')==report['arm'] and call['kwargs'].get('gripper')==1:
    close_end=native;break
  motion_start=steps.index(close_end) if close_end in steps else 0
  result=tracker.selected_motion(primitive,target,report['arm'],observations,**({} if baseline else {'motion_start':motion_start}))
  alternatives={}
  for candidate in alternatives.values():
   a=candidate.pop('active_anchor',None)
   if a is not None:candidate['tracks_available_for_recheck']=len(a['pixels_xy'])
  anchor=result.pop('active_anchor',None);active=None
  archived_active=report.get('active_view') or {}
  if anchor is not None and archived_active.get('camera')==camera and archived_active.get('capture_step') is not None:
   active=tracking.verify_after_wrist_shift(observation(archived_active['start_step']),observation(archived_active['capture_step']),camera,anchor)
  first,last=(kin.fk(report['arm'],tools._shown(o)[f"{report['arm']}_arm_joint_state"]) for o in (observations[0],observations[-1]))
  primitive.env=SimpleNamespace(get_obs=lambda:observations[-1],get_status=lambda:{'step':steps[-1]})
  passive=grasp.verify_lift(primitive,target,observations[0],kin.tcp(last)-kin.tcp(first),report['gripper_holding'],report['arm'],observation(target.step),rotation=last[:3,:3]@first[:3,:3].T,start_tcp=kin.tcp(first))
  combined=passive['status']
  if result['status']=='stationary':combined='stationary'
  elif result['status']=='confirmed' and combined!='stationary' and any(v.get('carry_overlap',0)>=.55 for v in passive.get('views',{}).values()):combined='confirmed'
  if active is not None and active['status']=='confirmed' and combined=='unknown':
   head=passive.get('views',{}).get('cam_head',{})
   if head.get('rest')=='no_match' and head.get('preclose_overlap',0)>=.65 and not any(v.get('competing_instances') for v in passive.get('views',{}).values()):combined='confirmed'
  if not report['gripper_holding'] and combined=='confirmed':raise ValueError('Unexpected empty-gripper confirmation')
  results.append(dict(name=row['name'],original_status=report['status'],original_tracker=report.get('selected_motion'),
       diagnostic=diag,replay=result,alternative_cameras=alternatives,active_replay=active,passive_replay=passive,combined_status=combined,track_points_for_recheck=0 if anchor is None else len(anchor['pixels_xy']),steps=steps))
  (out/'results.json').write_text(json.dumps(results,indent=2)+'\n');print(row['name'],diag,result.get('status'),result.get('seed_overlap'),flush=True)


if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--baseline',action='store_true');args=parser.parse_args();args.out.mkdir(exist_ok=True,parents=True);run(args.out,args.baseline)
