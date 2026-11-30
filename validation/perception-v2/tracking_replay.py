"""Real RoboDojo RGB plus explicitly synthetic occlusion/reveal perturbations."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from pycocotools import mask as masks
from pyrualean.surface_geometry import reconstruct
from pyrualean.support_motion import SupportMotion
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.perception_belief import decision_view_score
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
root=Path(__file__).resolve().parents[2]
fixture=Path('/home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/fixtures/general_pickup')
manifest=json.load(open(fixture/'manifest.json'))
target=manifest['targets'][0];rle=dict(target['mask_rle']);rle['counts']=rle['counts'].encode()
head_mask=masks.decode(rle).astype(bool)
segments=root/'outputs/perception-only-sam-r2'
entry=next(x for x in json.load(open(segments/'index.json')) if x['scene']=='general_pickup' and x['camera']=='cam_right_wrist')
wrist_mask=np.load(segments/entry['file'])['masks'][0]
names=['cam_head','cam_right_wrist']
samples=[]
for name,mask in zip(names,[head_mask,wrist_mask]):
 rgb=cv2.cvtColor(cv2.imread(str(fixture/(name+'.png'))),cv2.COLOR_BGR2RGB)
 samples.append((calibrated_view(manifest['cameras'][name]),mask,rgb))
raw=np.load(root/'outputs/perception-only-learned-r2/general_pickup-cam_right_wrist.npz')
class Matcher:
 calls=0;max_calls=32
 def match(self,a,b):
  self.calls+=1
  return {k:raw[k] for k in raw.files}
surface=reconstruct(samples,matcher=Matcher(),min_world_z=.762)
if surface['status']!='measured':raise RuntimeError('No measured source surface')
tracker=SupportMotion(surface['points'],samples,names,anchors_rc=surface['anchors_rc'])
all_views={name:calibrated_view(value) for name,value in manifest['cameras'].items()}
landmark=np.mean(surface['points'],axis=0)
hypotheses=np.array([landmark,landmark+[0,0,.06]])
view_scores={name:decision_view_score(view,hypotheses,{},all_views['cam_right_wrist'].pos,identity=True)
             for name,view in all_views.items()}
rows=[]
for frame,mode in enumerate(['original','occluded','occluded','revealed']):
 images={}
 for name,(view,mask,rgb) in zip(names,samples):
  image=rgb.copy()
  if mode=='occluded':
   rows_,cols_=np.nonzero(mask)
   image[max(0,rows_.min()-8):rows_.max()+9,max(0,cols_.min()-8):cols_.max()+9]=32
  cv2.imwrite(str(a.out/(str(frame)+'-'+name+'.png')),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
  images[name]=(view,image)
 reading=tracker.observe(images)
 rows.append({'frame':frame,'synthetic_perturbation':mode,'reading':reading})
# Wrong-scene pixels retain the original identity binding and calibration.
wrong={}
for name,(view,_,_) in zip(names,samples):
 rgb=cv2.cvtColor(cv2.imread(str(fixture.parent/'stack_blocks'/(name+'.png'))),cv2.COLOR_BGR2RGB)
 wrong[name]=(view,rgb)
rows.append({'frame':4,'synthetic_perturbation':'wrong_scene','reading':tracker.observe(wrong)})
(a.out/'results.json').write_text(json.dumps({'source':'real recorded RGB','perturbations':'synthetic',
 'robot_actions':0,'view_scores':view_scores,'initial_points':len(surface['points']),'tracker_views':list(tracker.frames),'cases':rows},indent=2)+'\n')
print([(r['synthetic_perturbation'],r['reading']['status'],r['reading']['motion']['status']) for r in rows])
