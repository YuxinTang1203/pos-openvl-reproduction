"""Offline RGB-only relation probe. Scoring labels live in a separate file.

No simulator process, control API, object truth, old locate coordinates or cached
height is read by this runner. Camera poses come from archived public robot state.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from PIL import Image
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts.sam3_service import RemoteSam3
from pyrualean.relation_perception import free_geometry,support_relation

ROOT=Path(__file__).resolve().parents[2]
EPISODES={
 'original':('outputs/simple-transfer-v1/stack46/stack_blocks-46/simple',[1,5,7,11,12,13,14,22,23,24,27]),
 'retained':('outputs/result-perception-v1/stack46/stack_blocks-46/simple',[16]),
}
QUERIES={'target':'light grained wooden block','reference':'purple block'}


def run(out):
 out.mkdir(parents=True,exist_ok=True)
 client=RemoteSam3('http://127.0.0.1:47821',timeout_s=60)
 results=[]
 for episode,(relative,steps) in EPISODES.items():
  p=ROOT/relative; states={}
  for f in sorted((p/'openvl_visual').glob('visual_history_state_*.json')):
   data=json.loads(f.read_text());v=data.get('value',{})
   if v.get('step') is not None:states[v['step']]=v
  for step in steps:
   start=time.monotonic();v=states[step]; native={}
   for arm in ('left','right'):
    native[arm+'_ee_pose']=[*v[arm]['eef_pos'],*v[arm]['eef_quat']]
    native[arm+'_arm_joint_state']=v[arm]['joints']
   observations={'target':[],'reference':[]};sources=[]
   for camera in ('cam_head','cam_left_wrist','cam_right_wrist'):
    imagefile=p/'steps'/f'{step:04d}'/(camera+'.png')
    rgb=np.asarray(Image.open(imagefile).convert('RGB'))
    view=sight.head_view() if camera=='cam_head' else sight.wrist_view(native[('left' if 'left' in camera else 'right')+'_ee_pose'])
    own=None if camera=='cam_head' else ('left' if 'left' in camera else 'right')
    robot=sight.robot_pixels(view,native,own=own,scale=1.,between=False)
    masks={}
    for role,query in QUERIES.items():
     cache=out/f'{episode}-{step}-{camera}-{role}.npz'
     if cache.exists():
      arr=np.load(cache);mask=arr['mask'];score=float(arr['score'])
     else:
      candidate=client.segment(rgb,text_prompt=query,min_score=.2)
      mask=candidate.mask if candidate.found else np.zeros(rgb.shape[:2],bool)
      score=candidate.score or 0
      np.savez_compressed(cache,mask=mask,score=score)
     masks[role]=mask
    for role in QUERIES:
     if masks[role].sum()>=16:
      other=masks['reference' if role=='target' else 'target']
      observations[role].append((view,masks[role],(robot & ~masks[role])|other))
    sources.append({'file':str(imagefile.relative_to(ROOT)),'sha256':hashlib.sha256(imagefile.read_bytes()).hexdigest(),'camera':camera,'pose':view.pose.tolist(),'mask_pixels':{k:int(m.sum()) for k,m in masks.items()}})
   geometry={role:free_geometry(obs) for role,obs in observations.items()}
   row={'episode':episode,'step':step,**geometry,'relation':support_relation(geometry['target'],geometry['reference']), 'sources':sources,'robot_gripper_open':{a:v[a]['gripper'] for a in ('left','right')},'seconds':time.monotonic()-start}
   results.append(row);(out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
   print(episode,step,row['relation'],flush=True)
 # Freeze the already-successful prefix for future replay; never execute it here.
 p=ROOT/EPISODES['original'][0]
 calls=[json.loads(x) for x in (p/'calls.jsonl').read_text().splitlines()]
 prefix=[c for c in calls if c['stateful'] and c['index']<=87]
 (out/'frozen-success-actions.json').write_text(json.dumps({'source':str(p.relative_to(ROOT)),'calls':prefix,'executed':False},indent=2)+'\n')

if __name__=='__main__':
 cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,default=ROOT/'outputs/support-relations-offline');args=cli.parse_args();run(args.out)
