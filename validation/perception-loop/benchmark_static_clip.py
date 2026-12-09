"""Compare two-view vs three-view reconstruction from the same tracked RGB clip.

Known camera poses only. No object state enters inference. Multi-view fitting
uses the same pixel-noise, parallax, reprojection and uncertainty thresholds.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
from pyrualean.cotracker_tracking import track_clip
from pyrualean.hosts.robodojo_sight import View
from pyrualean.phase_geometry import triangulate_point


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prefixes',type=int,nargs='+',help='Separate causal prefix inferences, keeping original queries')
    p.add_argument('--offline-checkpoint',type=Path,help='Official complete-clip CoTracker3 checkpoint comparison')
    a=p.parse_args()
    manifest=json.loads((a.input/'manifest.json').read_text());path=a.input/manifest['packet']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['sha256']
    with np.load(path) as d: video,poses,queries,k=d['video'],d['poses'],d['queries_rc'],d['intrinsic']
    views=[View(k,pose,video.shape[1:3]) for pose in poses]
    result=dict(scope=__doc__,manifest=manifest,methods={},tracks={})
    offline=None
    if a.offline_checkpoint:
        import torch
        from cotracker.predictor import CoTrackerPredictor
        offline=CoTrackerPredictor(checkpoint=str(a.offline_checkpoint),offline=True).to('cuda').eval()
        result['tracker']=dict(mode='official_offline',checkpoint=str(a.offline_checkpoint),
            sha256=hashlib.sha256(a.offline_checkpoint.read_bytes()).hexdigest())
    else:
        result['tracker']=dict(mode='existing_online_completed_clip')
    for length in (a.prefixes or [len(video)]):
      assert 3<=length<=len(video)
      started=monotonic()
      if offline is None:
          xy,visible=track_clip(video[:length],queries[:,::-1],device='cuda')
      else:
          with torch.inference_mode():
              tensor=torch.from_numpy(np.ascontiguousarray(video[:length])).float().cuda().permute(0,3,1,2)[None]
              query=torch.as_tensor(np.c_[np.zeros(len(queries)),queries[:,::-1]],dtype=torch.float32,device='cuda')[None]
              tracked,reported=offline(tensor,queries=query)
              xy,visible=tracked[0].cpu().numpy(),reported[0].cpu().numpy()>.5
          assert np.allclose(xy[0],queries[:,::-1],atol=1.)
          visible &= np.isfinite(xy).all(2) & (xy>=0).all(2) & (xy<np.array(video.shape[1:3][::-1])).all(2)
      result['tracks'][str(length)]=dict(queries_rc=queries.tolist(),xy=xy.tolist(),visible=visible.tolist(),seconds=monotonic()-started)
      rc=xy[:,:,::-1]
      for mode,indices in [('two_view',[0,length-1]),('three_view',[0,length//2,length-1])]:
        points=[]
        for i,query in enumerate(queries):
            if not visible[indices,i].all():
                points.append(dict(query_rc=query.tolist(),status='unknown',reason='not_visible_in_support_views'))
                continue
            fit=triangulate_point([views[j] for j in indices],rc[indices,i],pixel_sigma_px=2.,
                                  min_ray_angle_deg=5.,max_reprojection_px=4.,max_std_m=.020)
            fit['query_rc']=query.tolist()
            fit['end_step']=manifest['native_steps'][length-1]
            if fit['status']=='ok':
                sampled=np.unique(np.linspace(0,length-1,min(9,length),dtype=int))
                residuals=[]
                for j in sampled:
                    if visible[j,i]:
                        r,c,z=views[j].project(fit['xyz_m'])
                        residuals.append(float(np.linalg.norm([r-rc[j,i,0],c-rc[j,i,1]])))
                fit['heldout_reprojection_p90_px']=float(np.percentile(residuals,90))
            points.append(fit)
        name=mode+(f'_{length}frames' if a.prefixes else '')
        result['methods'][name]=points
        print(name,sum(f['status']=='ok' for f in points),'/',len(points),flush=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
