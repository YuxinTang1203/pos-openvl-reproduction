"""Expose the pre-close/lift interval without silently transferring an old mask."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();rows=[]
for f in sorted(a.root.glob('*/clip.npz')):
    actions=json.loads((f.parent/'actions.json').read_text())
    close=next(x for x in actions if x['tool']=='grip')
    with np.load(f) as x:
        end_close=int(x['motion_start']);start=end_close-int(close['steps'])
        fields={k:x[k] for k in ('K','camera_pose','top_z','arm')}
        np.savez_compressed(f.parent/'short-clip.npz',rgb=x['rgb'][start:],joints=x['joints'][start:],
            motion_start=end_close-start,reference_rgb=x['rgb'][0],reference_mask=x['mask'],**fields)
        rows.append(dict(id=f.parent.name,frames=len(x['rgb'])-start,raw_start_index=start,
                         closure_index=end_close-start,mask_status='Historical reference only; segment or associate on current first frame before using as seeds.'))
(a.root/'short-manifest.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows))
