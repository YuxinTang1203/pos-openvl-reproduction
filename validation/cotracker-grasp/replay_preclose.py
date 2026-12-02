"""Replay frozen current-frame SAM candidates with the shared runtime seed gate."""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np
from pyrualean import sam3_grasp
from pyrualean.preclose_tracking import seed_current_target
from evaluate_samples import evaluate

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--segmentation',type=Path,required=True)
p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',default='unused-if-no-seeds');p.add_argument('--device',default='cpu');a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);rows=[]
for source in sorted(a.root.glob('*/short-clip.npz')):
    name=source.parent.name;cached=a.segmentation/name/'association.npz'
    with np.load(source) as x:data={k:x[k] for k in x.files}
    with np.load(cached) as x:
        rgb=x['rgb'];robot=x['robot'];masks=x['masks'];expected=x['expected']
    if not np.array_equal(rgb,data['rgb'][0]):raise ValueError('Current segmentation/source RGB mismatch')
    seeds,gate=seed_current_target(rgb,masks,expected,robot)
    folder=a.out/name;folder.mkdir()
    clean=[m & ~robot for m in masks];idx,_,_=sam3_grasp.associate(expected,clean)
    if idx is not None:
        current=clean[idx];cv2.imwrite(str(folder/'current-mask.png'),current.astype(np.uint8)*255)
        interior=cv2.erode(current.astype(np.uint8),np.ones((5,5),np.uint8))
        gate.update(raw_candidate_pixels=int(masks[idx].sum()),excluded_robot_pixels=int((masks[idx]&robot).sum()))
        np.savez_compressed(folder/'clip.npz',**{k:data[k] for k in ('rgb','joints','K','camera_pose','top_z','motion_start','arm')},mask=current)
    if seeds is None:
        models={b:dict(status='unknown',reason=gate['reason'],tracker_invoked=False) for b in ('lk','cotracker3')}
    else:
        models=evaluate(folder/'clip.npz',a.checkpoint,a.device)['models']
        for r in models.values():r['tracker_invoked']=True
    label=next(r['label'] for r in json.loads((a.root/'labels.json').read_text())['samples'] if r['id']==name)
    rows.append(dict(id=name,label=label,frames=len(data['rgb']),gate=gate,models=models,
                     segmentation_sha256=hashlib.sha256(cached.read_bytes()).hexdigest(),
                     current_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
(a.out/'comparison.json').write_text(json.dumps(dict(device=a.device,rows=rows),indent=2))
print(json.dumps(rows,indent=2))
