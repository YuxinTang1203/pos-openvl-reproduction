"""Test forward/backward consistency on frozen CoTracker output, without labels."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from pyrualean.cotracker_tracking import track_clip


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads((a.dataset/'manifest.json').read_text())
    report=json.loads(a.report.read_text())
    report['cycle_threshold_px']=4.
    for case,row in zip(manifest['clips'],report['clips']):
        assert case['id']==row['id']
        raw=row['models']['cotracker3']
        t,n=len(case['native_steps']),len(row['queries_rc'])
        xy=np.asarray(raw['xy']).reshape(t,n,2)
        vis=np.asarray(raw['visible'],bool).reshape(t,n)
        keep=np.flatnonzero(vis[-1])
        checked=np.zeros_like(vis)
        start=time.monotonic()
        if len(keep):
            video=np.load(a.dataset/case['packet'])['video']
            back,bvis=track_clip(video[::-1].copy(),xy[-1,keep],checkpoint=a.checkpoint,device='cuda')
            difference=np.linalg.norm(back[::-1]-xy[:,keep],axis=2)
            checked[:,keep]=vis[:,keep] & bvis[::-1] & (difference<=4.) & (difference[0]<=4.)
            torch.cuda.synchronize()
        row['models']['cotracker3_cycle']=dict(xy=raw['xy'],visible=checked.tolist(),
            seconds=raw['seconds']+time.monotonic()-start)
        print(case['id'],'end visible',int(checked[-1].sum()),flush=True)
        a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    torch.set_num_threads(3)
    main()
