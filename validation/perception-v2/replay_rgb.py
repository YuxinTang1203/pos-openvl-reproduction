"""Diagnostic replay on archived RGB/calibration; no model calls or robot actions."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from pycocotools import mask as masks
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.surface_geometry import reconstruct, register

parser=argparse.ArgumentParser()
parser.add_argument('fixtures',type=Path)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
results=[]
for scene in ('general_pickup','press_by_number','stack_blocks'):
    root=args.fixtures/scene
    manifest=json.loads((root/'manifest.json').read_text())
    rgb={name:cv2.cvtColor(cv2.imread(str(root/(name+'.png'))),cv2.COLOR_BGR2RGB)
         for name in manifest['cameras']}
    views={name:calibrated_view(meta) for name,meta in manifest['cameras'].items()}
    for target in manifest['targets']:
        rle=dict(target['mask_rle'])
        if isinstance(rle['counts'],str):rle['counts']=rle['counts'].encode()
        mask=masks.decode(rle).astype(bool)
        for camera in ('cam_left_wrist','cam_right_wrist'):
            # Only pairs anchored inside the archived head mask. Full wrist image
            # is correspondence search context, not a segmented object claim.
            samples=[(views['cam_head'],mask,rgb['cam_head']),
                     (views[camera],np.ones(rgb[camera].shape[:2],bool),rgb[camera])]
            surface=reconstruct(samples)
            row={'scene':scene,'target':target['id'],'camera':camera,
                 'status':surface['status'],'reason':surface.get('reason'),
                 'points':len(surface.get('points',[])),
                 'diagnostics':surface.get('diagnostics'),
                 'selected_head_rgb_sha256':hashlib.sha256(rgb['cam_head'].tobytes()).hexdigest(),
                 'wrist_semantics':'unsegmented search context',
                 'task_success_evaluated':False}
            if surface['status']=='measured':
                repeat=register(surface,surface)
                row.update(repeated_frame_motion=repeat['status'],
                           fitted_normal=surface['normal'].tolist(),sigma_m=surface['sigma_m'])
            results.append(row)
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps({'scope':'archived RGB geometry diagnostic only',
                                'robot_actions':0,'model_calls':0,'cases':results},indent=2)+'\n')
print(json.dumps({'cases':len(results),'measured':sum(r['status']=='measured' for r in results),
                  'unknown':sum(r['status']=='unknown' for r in results),
                  'partial':sum(r['status']=='partial' for r in results)}))
