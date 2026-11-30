"""Frozen RoboDojo RGB correspondence diagnostic; no robot or agent execution."""
import argparse,json,time
from pathlib import Path
import cv2
import numpy as np
from pycocotools import mask as masks
from pyrualean.mast3r_geometry import Mast3rMatcher
from pyrualean.mast3r_auto_v36 import inside
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.phase_geometry import triangulate_point

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=False)
base=Path('/home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/fixtures')
matcher=Mast3rMatcher('/home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-mast3r-v35-20261116/vendor/mast3r',
 '/home/hdd/tangyuxin/projects/model-weights/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth',sample_stride=4)
rows=[]
for scene in ['general_pickup','press_by_number','stack_blocks','general_pickup_close','press_by_number_close','stack_blocks_close']:
 root=base/scene;manifest=json.loads((root/'manifest.json').read_text())
 names=['cam_head','cam_left_wrist','cam_right_wrist']
 rgb={n:cv2.cvtColor(cv2.imread(str(root/(n+'.png'))),cv2.COLOR_BGR2RGB) for n in names}
 views={n:calibrated_view(manifest['cameras'][n]) for n in names}
 for camera in names[1:]:
  started=time.monotonic()
  result=matcher.match(rgb['cam_head'],rgb[camera])
  np.savez_compressed(args.out/(scene+'-'+camera+'.npz'),**{k:result[k] for k in ('rc_a','rc_b','descriptor_cosine')})
  for target in manifest['targets']:
   rle=dict(target['mask_rle']);rle['counts']=rle['counts'].encode()
   mask=masks.decode(rle).astype(bool);selected=inside(mask,result['rc_a'])
   accepted=[];rejections={}
   for a,b in zip(result['rc_a'][selected],result['rc_b'][selected]):
    fit=triangulate_point([views['cam_head'],views[camera]],[a,b],min_ray_angle_deg=5.,
                          max_reprojection_px=1.5,max_std_m=.006)
    if fit['status']=='ok':accepted.append(fit['xyz_m'])
    else:rejections[fit['reason']]=rejections.get(fit['reason'],0)+1
   rows.append({'scene':scene,'camera':camera,'target':target['id'],
                'source_matches':int(selected.sum()),'accepted_points':len(accepted),
                'rejections':rejections,'points_m':accepted,'correspondence_wall_s':time.monotonic()-started,
                'target_instance_verified':False})
  (args.out/'results.json').write_text(json.dumps({'robot_actions':0,'agent_calls':0,'cases':rows},indent=2)+'\n')
  print(scene,camera,[(r['target'],r['accepted_points']) for r in rows if r['scene']==scene and r['camera']==camera],flush=True)
