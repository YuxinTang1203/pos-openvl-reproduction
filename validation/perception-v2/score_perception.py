"""Paired perception replay on frozen RGB, SAM candidates and learned matches."""
import argparse,importlib.util,json,subprocess
from pathlib import Path
import cv2,numpy as np
from pycocotools import mask as masks
from pyrualean.surface_geometry import reconstruct
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.mast3r_auto_v36 import inside
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
root=Path(__file__).resolve().parents[2]
args.out.mkdir(parents=True,exist_ok=False)
baseline=args.out/'baseline_surface.py'
baseline.write_text(subprocess.check_output(['git','show','ca3df69:source/src/pyrualean/surface_geometry.py'],cwd=root,text=True))
spec=importlib.util.spec_from_file_location('pyrualean._frozen_surface',baseline)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
fixture=Path('/home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/fixtures')
learned=root/'outputs/perception-only-learned-r2'
segment=root/'outputs/perception-only-sam-r2'
index=json.loads((segment/'index.json').read_text())
rows=[]
for scene in ['general_pickup','press_by_number','stack_blocks','general_pickup_close','press_by_number_close','stack_blocks_close']:
 folder=fixture/scene;meta=json.loads((folder/'manifest.json').read_text())
 head=cv2.cvtColor(cv2.imread(str(folder/'cam_head.png')),cv2.COLOR_BGR2RGB)
 head_view=calibrated_view(meta['cameras']['cam_head'])
 for camera in ('cam_left_wrist','cam_right_wrist'):
  target_rgb=cv2.cvtColor(cv2.imread(str(folder/(camera+'.png'))),cv2.COLOR_BGR2RGB)
  target_view=calibrated_view(meta['cameras'][camera])
  loaded=np.load(learned/(scene+'-'+camera+'.npz'))
  matches={key:loaded[key] for key in loaded.files}
  class FrozenMatcher:
   calls=0
   max_calls=32
   def match(self,a,b):
    self.calls+=1
    return matches
  for target in meta['targets']:
   rle=dict(target['mask_rle']);rle['counts']=rle['counts'].encode()
   source_mask=masks.decode(rle).astype(bool)
   entry=next(r for r in index if r['scene']==scene and r['camera']==camera and r['query']==target['query'])
   candidates=np.load(segment/entry['file'])['masks']
   source=inside(source_mask,matches['rc_a'])
   candidates_support=[inside(mask,matches['rc_b']) for mask in candidates]
   ranked=sorted([(int((support&source).sum()),i) for i,support in enumerate(candidates_support)],reverse=True)
   choice=None;reason=None
   if not ranked or not source.any():
    reason='no_cross_view_candidate'
   else:
    best,which=ranked[0];rival=ranked[1][0] if len(ranked)>1 else 0
    if (best/max(1,int(source.sum()))<.6 or best/max(1,int(candidates_support[which].sum()))<.6
            or (rival and (best-rival)/max(best,1)<.2)):
     reason='cross_instance_ambiguity'
    else:choice=which
   row={'scene':scene,'camera':camera,'target':target['id'],'selected_candidate':choice,
        'association_reason':reason,'candidate_count':len(candidates)}
   if choice is None:
    for name in ('baseline','patch','learned'):
     row[name]={'status':'unknown','reason':reason,'points':0}
   else:
    samples=[(head_view,source_mask,head),(target_view,candidates[choice],target_rgb)]
    backends={'baseline':module.reconstruct(samples),'patch':reconstruct(samples,min_world_z=.762),
              'learned':reconstruct(samples,matcher=FrozenMatcher(),min_world_z=.762)}
    for name,result in backends.items():
     row[name]={k:result[k] for k in ('status','reason','sigma_m','capabilities','diagnostics') if k in result}
     row[name]['points']=len(result.get('points',[]))
     if len(result.get('points',[])):
      np.savez_compressed(args.out/(scene+'-'+camera+'-'+target['id'].replace(':','_')+'-'+name+'.npz'),
                          points=result['points'],descriptors=result['descriptors'])
   rows.append(row)
 summary={'robot_actions':0,'agent_calls':0,'same_frozen_inputs':True,'cases':rows,
          'not_measured':['object_pose_ground_truth_error','identity_truth_accuracy','task_success'],
          'counts':{method:{status:sum(r[method]['status']==status for r in rows)
                           for status in ('measured','partial','unknown')} for method in ('baseline','patch','learned')}}
 (args.out/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary['counts']))
