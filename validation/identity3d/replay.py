"""Frozen RGB replay; export sensor-only packets before model inference/scoring."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from pycocotools.mask import decode

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'validation/interaction-recovery'))
from replay_lift_pose import rgb_at
from score_official import records, evaluate_lift
from pyrualean.hosts import robodojo_kinematics as kin, robodojo_tools as tools, robodojo_sight as sight
from pyrualean.mast3r_auto_v36 import meta
from pyrualean.mast3r_geometry import Mast3rMatcher
from pyrualean import identity3d, sam3_grasp
from pyrualean.mast3r_auto_v36 import inside

CASES={
 'tube_success':'generic-feature-insertion-end-face/layout54/insert_tubes-54/transfer',
 'tube_unknown_left':'live-identity-frozen-v1/alignment54-0/insert_tubes-54/local',
 'tube_unknown_right':'live-insertion-reconnect-r8/alignment54-0/insert_tubes-54/local',
 'regrasp_success':'frozen-r15-identity-v1/stack_blocks-46/positive',
 'empty':'frozen-r15-identity-v1/stack_blocks-46/empty',
 'wrong':'frozen-r15-wrong-v2/stack_blocks-46/wrong',
}
CAMERAS=('cam_head','cam_left_wrist','cam_right_wrist')


def write(path, data):
 path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')


def frozen_mask():
 p=ROOT/'outputs/generic-interaction-loop-r15/placement-0/stack_blocks-46/local'
 es=records(p/'observation_phases/events.jsonl')
 selected=next(e['report'] for e in es if e.get('type')=='interaction_loop' and e['report']['reason']=='prepared')
 measured=next(e['report'] for e in es if e.get('type')=='scene_adaptation' and e['report'].get('status')=='measured')
 binding=selected['binding']; data=json.loads((p/'openvl_visual'/f"{binding['binding_id']}.json").read_text())
 mask=decode({'size':[data['orig_img_h'],data['orig_img_w']],'counts':data['pred_masks'][binding['candidate_number']-1]}).astype(bool)
 rows,cols=np.nonzero(mask); view=sight.head_view(); xy,valid=view.on_plane(rows,cols,selected['target_geometry']['top_z_m'])
 surface=np.c_[xy[valid],np.full(valid.sum(),selected['target_geometry']['top_z_m'])]
 joints={e['step']:e['joints'] for e in records(p/'bench/native-feedback-truth.jsonl')}
 first,last=(kin.fk('left',joints[s]['left']) for s in (23,54))
 surface=(surface-selected['target_geometry']['center_xyz_m'])@(last[:3,:3]@first[:3,:3].T).T+measured['center_xyz_m']
 # Reproduce the fixture's existing selected silhouette, not evaluator geometry.
 return sam3_grasp.projected_mask(view,surface)


def prepare(out):
 manifest=[]; labels=[]
 for name, relative in CASES.items():
  folder=ROOT/'outputs'/relative
  report=[e for e in records(folder/'observation_phases/events.jsonl') if e.get('type')=='interaction_perception'][-1]
  steps=[report[k] for k in ('source_step','preclose_native_step','after_native_step')]
  frames={e['step']:e for e in records(folder/'bench/native-feedback-truth.jsonl')}
  # Only joints enter perception. Object positions stay in separate scorer output.
  sensor_joints={s:frames[s]['joints'] for s in steps}
  videos={cam:next((folder/'bench/eval_result').rglob(f'*_{cam}_*.mp4')) for cam in CAMERAS}
  data={}; calibration={}; poses=[]
  for phase,step in zip(('source','before','after'),steps):
   state={}
   for arm in kin.ARMS:
    pose=kin.fk(arm,sensor_joints[step][arm]); state[f'{arm}_ee_pose']=[*pose[:3,3],*kin.quat_wxyz(pose[:3,:3])]
   poses.append(kin.fk(report['arm'],sensor_joints[step][report['arm']]))
   calibration[phase]={}
   for cam in CAMERAS:
    data[f'{phase}_{cam}']=rgb_at(videos[cam],step)
    calibration[phase][cam]=meta(tools._view(cam,state))
  camera='cam_head'
  if name in ('regrasp_success','empty','wrong'):
   mask=frozen_mask(); mask_source='original frozen r15 selected silhouette transformed by recorded RGB-derived placement; no truth'
  else:
   calls=[c for c in records(folder/'calls.jsonl') if c['tool']=='locate_mask' and c['kwargs'].get('source_step')==steps[0]
          and c['summary'].get('center_xyz') is not None and np.linalg.norm(np.subtract(c['summary']['center_xyz'],report['anchor_xyz_m']))<1e-5]
   if len(calls)!=1: raise ValueError(f'{name}: expected one original selected mask, got {len(calls)}')
   call=calls[0];camera=call['kwargs']['camera'];mask=decode(call['kwargs']['mask_rle']).astype(bool)
   mask_source=f'original locate_mask call {call["index"]}'
  if mask is None: raise ValueError('Missing source mask')
  data['mask']=mask
  data['motion']=poses[2]@np.linalg.inv(poses[1])
  data['anchor']=np.array(report['anchor_xyz_m'])
  np.savez_compressed(out/f'{name}.npz',**data)
  row=dict(name=name,episode=str(folder),steps=steps,camera=camera,calibration=calibration,
           holding=report['gripper_holding'],baseline=report['status'],mask_source=mask_source,
           packet_sha256=hashlib.sha256((out/f'{name}.npz').read_bytes()).hexdigest())
  manifest.append(row)
  labels.append(dict(name=name,**evaluate_lift(frames,report['arm'],*steps,report['anchor_xyz_m'])))
 write(out/'manifest.json',manifest);write(out/'labels-score-only.json',labels)
 write(out/'policy.json',dict(model='MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric',
     policy=identity3d.POLICY,sample_stride=4,gate='at least one unknown carried recovered; no baseline confirmed lost; no added negative false positive; all cases scored; then consider live test',
     input_contract='RGB + original selection + robot kinematics only; scorer labels never loaded by infer',
     limitation='3D-trained descriptors + calibrated triangulation; no predicted point-map metric depths; small diagnostic set, not generalization estimate'))


def infer(out):
 matcher=Mast3rMatcher(ROOT/'assets/multiview/mast3r',ROOT/'assets/multiview/model',sample_stride=4)
 start=time.monotonic();matcher.load();load_s=time.monotonic()-start
 rows=[]
 for row in json.loads((out/'manifest.json').read_text()):
  data=np.load(out/f'{row["name"]}.npz')
  packet={phase:{cam:dict(rgb=data[f'{phase}_{cam}'],meta=row['calibration'][phase][cam]) for cam in CAMERAS} for phase in ('source','before','after')}
  packet.update(camera=row['camera'],holding=row['holding'],**{k:data[k] for k in ('mask','motion','anchor')})
  start=time.monotonic();result=identity3d.infer(packet,matcher)
  rows.append(dict(name=row['name'],baseline=row['baseline'],result=result,wall_s=time.monotonic()-start))
  write(out/'predictions.json',dict(model_load_s=load_s,rows=rows))
  print(row['name'],result,flush=True)


def score(out):
 pred=json.loads((out/'predictions.json').read_text()); labels={r['name']:r for r in json.loads((out/'labels-score-only.json').read_text())}
 rows=[]
 for r in pred['rows']:
  label=labels[r['name']]; rows.append({**r,'score':label,'assisted':'confirmed' if r['baseline']=='confirmed' or r['result']['status']=='confirmed' else r['baseline']})
 recovery=sum(r['baseline']=='unknown' and r['assisted']=='confirmed' and r['score']['truth']=='carried' for r in rows)
 added_fp=sum(r['baseline']!='confirmed' and r['assisted']=='confirmed' and r['score']['truth']!='carried' for r in rows)
 complete=len(rows)==len(CASES) and all(r['score']['truth']!='unscored' for r in rows)
 write(out/'score.json',dict(rows=rows,model_load_s=pred['model_load_s'],unknown_recovered=recovery,added_false_positives=added_fp,
       gate_passed=bool(complete and recovery>0 and added_fp==0),live_test_authorized_by_evidence=bool(complete and recovery>0 and added_fp==0)))
 print(json.dumps({r['name']:{'truth':r['score']['truth'],'baseline':r['baseline'],'model':r['result']['status'],'assisted':r['assisted']} for r in rows},indent=2))


def diagnose(out):
 """Independent pixel-shift sanity check and source-mask temporal match overlays."""
 matcher=Mast3rMatcher(ROOT/'assets/multiview/mast3r',ROOT/'assets/multiview/model',sample_stride=4)
 for name in ('tube_success','tube_unknown_left','tube_unknown_right'):
  data=np.load(out/f'{name}.npz'); a=data['source_cam_head']; b=data['after_cam_head']
  result=matcher.match(a,b); keep=inside(data['mask'],result['rc_a'])
  rc0,rc1=result['rc_a'][keep],result['rc_b'][keep]
  np.savez_compressed(out/f'{name}-temporal-matches.npz',rc_source=rc0,rc_after=rc1,cosine=result['descriptor_cosine'][keep])
  image=np.concatenate([a,b],axis=1).copy()
  for x,y in zip(rc0[::3],rc1[::3]):
   cv2.line(image,tuple(np.rint(x[::-1]).astype(int)),tuple(np.rint(y[::-1]+[a.shape[1],0]).astype(int)),(255,0,0),1)
  cv2.imwrite(str(out/f'{name}-temporal-matches.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
 data=np.load(out/'tube_unknown_left.npz'); a=data['source_cam_head']; b=np.zeros_like(a); b[:,32:]=a[:,:-32]
 # Use a new matcher/cache because this sanity case deliberately uses a coarser stride.
 matcher.sample_stride=8;matcher.cache.clear();result=matcher.match(a,b);delta=result['rc_b']-result['rc_a']
 write(out/'coordinate-sanity.json',dict(synthetic_image_shift_rc=[0,32],matches=len(delta),
       median_match_displacement_rc=np.median(delta,axis=0).tolist(),fraction_within_3px=float((np.linalg.norm(delta-[0,32],axis=1)<3).mean())))


if __name__=='__main__':
 cli=argparse.ArgumentParser();cli.add_argument('mode',choices=('prepare','infer','score','diagnose'));cli.add_argument('--out',type=Path,required=True);args=cli.parse_args()
 args.out.mkdir(exist_ok=True,parents=True);globals()[args.mode](args.out)
