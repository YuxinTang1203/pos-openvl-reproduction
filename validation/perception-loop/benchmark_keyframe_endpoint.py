"""Evaluate direct RoMa endpoint re-association without static-scene triangulation.

No target mask or simulator labels are supplied. Endpoint precision therefore
includes wrong-instance matches. Intermediate frames are explicitly unobserved.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from pyrualean.roma_correspondence import RoMaMatcher, sample_correspondences


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',type=Path,nargs='+',required=True)
    p.add_argument('--reports',type=Path,nargs='+',required=True)
    p.add_argument('--outputs',type=Path,nargs='+',required=True)
    a=p.parse_args()
    matcher=RoMaMatcher(device='cuda')
    for dataset,path,out in zip(a.datasets,a.reports,a.outputs,strict=True):
        manifest=json.loads((dataset/'manifest.json').read_text())
        report=json.loads(path.read_text())
        report['endpoint_scope']='First to last RGB; source SAM mask, no target instance mask, no static geometry assumption'
        for clip,row in zip(manifest['clips'],report['clips'],strict=True):
            assert clip['id']==row['id']
            data=np.load(dataset/clip['packet'])
            video,mask=data['video'],data['mask']
            queries=np.asarray(row['queries_rc']).reshape(-1,2)
            t,n=len(video),len(queries)
            xy=np.zeros((t,n,2));visible=np.zeros((t,n),bool)
            xy[0]=queries[:,::-1];visible[0]=True
            start=time.monotonic()
            if n:
                pair=matcher._prepare_pair(None,[video[0],video[-1]],[mask,np.ones_like(mask)])
                rc,confidence,cycle,inside=sample_correspondences(pair,queries)
                good=inside & (confidence>=.2) & (cycle<=4.) & np.isfinite(rc).all(1)
                good&=(rc>=0).all(1)&(rc<mask.shape).all(1)
                xy[-1]=np.nan_to_num(rc[:,::-1]);visible[-1]=good
                torch.cuda.synchronize()
            row['models']['roma_action_endpoint']=dict(xy=xy.tolist(),visible=visible.tolist(),seconds=time.monotonic()-start)
            out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            print(clip['id'],'RoMa endpoint',int(visible[-1].sum()),flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    main()
