"""Freeze SAM3 wrist candidates on original RoboDojo RGB; no robot execution."""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np
from pyrualean.hosts.sam3_local import LocalSam3
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=False)
base=Path('/home/hdd/tangyuxin/projects/PyRUA-Lean/work/openvl-perception-sweep-20261120/fixtures')
sam=LocalSam3(checkpoint='/home/hdd/tangyuxin/projects/model-weights/sam3.pt')
index=[]
for scene in ['general_pickup','press_by_number','stack_blocks','general_pickup_close','press_by_number_close','stack_blocks_close']:
 root=base/scene;meta=json.loads((root/'manifest.json').read_text())
 for query in sorted(set(t['query'] for t in meta['targets'])):
  for camera in ['cam_left_wrist','cam_right_wrist']:
   rgb=cv2.cvtColor(cv2.imread(str(root/(camera+'.png'))),cv2.COLOR_BGR2RGB)
   candidates=sam.segment_all(rgb,text_prompt=query,min_score=.2)
   kept=[]
   for candidate in sorted(candidates,key=lambda c:c.score,reverse=True):
    mask=np.asarray(candidate.mask,bool)
    if not mask.any() or mask.mean()>.8:continue
    if any((mask&other).sum()/max(1,(mask|other).sum())>.9 for other in kept):continue
    kept.append(mask)
   key=scene+'-'+camera+'-'+hashlib.sha256(query.encode()).hexdigest()[:8]+'.npz'
   np.savez_compressed(args.out/key,masks=np.stack(kept) if kept else np.zeros((0,*rgb.shape[:2]),bool))
   index.append({'scene':scene,'camera':camera,'query':query,'file':key,'candidates':len(kept),
                 'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest()})
   (args.out/'index.json').write_text(json.dumps(index,indent=2)+'\n')
   print(scene,camera,query,len(kept),flush=True)
