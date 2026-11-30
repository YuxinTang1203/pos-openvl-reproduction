"""Known planar image warps test metric correspondence; not real object GT."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from pycocotools import mask as mask_utils
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.hosts.robodojo_sight import View
from pyrualean.surface_geometry import reconstruct
from pyrualean.mast3r_geometry import Mast3rMatcher
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
model=Mast3rMatcher('/home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-mast3r-v35-20261116/vendor/mast3r',
 '/home/hdd/tangyuxin/projects/model-weights/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth',sample_stride=4)
model.max_calls=32
base=Path('/home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/fixtures')
rows=[]
for scene,depth,baseline in [('general_pickup',.55,.18),('press_by_number',.65,.24),('stack_blocks',.75,.32)]:
 image=cv2.cvtColor(cv2.imread(str(base/scene/'cam_head.png')),cv2.COLOR_BGR2RGB)
 k=np.array([[500.,0,320],[0,500.,240],[0,0,1.]])
 first=np.eye(4);first[2,3]=1.6
 second=first.copy();second[0,3]=baseline
 views=[View(k,pose,(480,640)) for pose in (first,second)]
 mask=np.zeros((480,640),np.uint8);mask[130:350,280:500]=1
 shift=-500*baseline/depth
 affine=np.float32([[1,0,shift],[0,1,0]])
 target=cv2.warpAffine(image,affine,(640,480))
 target_mask=cv2.warpAffine(mask,affine,(640,480),flags=cv2.INTER_NEAREST).astype(bool)
 for name,rgb in [('paired',target),('blank',np.full_like(target,127))]:
  samples=[(views[0],mask.astype(bool),image),(views[1],target_mask,rgb)]
  surface=reconstruct(samples,matcher=model)
  errors=[]
  for point in surface.get('points',[]):
   row,col,_=views[0].project(point)
   expected=views[0].pos+views[0].rays(row,col)*depth
   errors.append(float(np.linalg.norm(point-expected)))
  row={'scene':scene,'case':name,'synthetic':True,'known_depth_m':depth,
       'status':surface['status'],'points':len(errors),
       'median_error_mm':float(np.median(errors)*1000) if errors else None,
       'p90_error_mm':float(np.quantile(errors,.9)*1000) if errors else None,
       'fraction_within_10mm':float(np.mean(np.asarray(errors)<.01)) if errors else None,
       'reason':surface.get('reason')}
  rows.append(row)
  (a.out/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
  print(row,flush=True)

# Current production reconstruction with a live model and independently frozen masks.
manifest=json.load(open(base/'general_pickup/manifest.json'))
rle=dict(manifest['targets'][0]['mask_rle']);rle['counts']=rle['counts'].encode()
source_mask=mask_utils.decode(rle).astype(bool)
root=Path(__file__).resolve().parents[2]
sam_root=root/'outputs/perception-only-sam-r2'
entry=next(x for x in json.load(open(sam_root/'index.json'))
           if x['scene']=='general_pickup' and x['camera']=='cam_right_wrist')
target_mask=np.load(sam_root/entry['file'])['masks'][0]
samples=[]
for name,mask in zip(('cam_head','cam_right_wrist'),(source_mask,target_mask)):
    rgb=cv2.cvtColor(cv2.imread(str(base/'general_pickup'/(name+'.png'))),cv2.COLOR_BGR2RGB)
    samples.append((calibrated_view(manifest['cameras'][name]),mask,rgb))
before=model.calls
surface=reconstruct(samples,matcher=model,min_world_z=.762)
live={'source':'recorded RoboDojo RGB','live_model':True,'status':surface['status'],
      'points':len(surface.get('points',[])),'inference_calls':model.calls-before,
      'diagnostics':surface.get('diagnostics'),'object_truth_error_measured':False}
(a.out/'live-production.json').write_text(json.dumps(live,indent=2)+'\n')
print(live,flush=True)
