"""Replay fixed 16-frame windows and validate static landmarks against current rays.

Experimental callback only, not installed in production. Every query and camera
pose comes from the frozen sensor packet. Static agreement is not a grasp test.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from pyrualean import continuous_observation as continuous
from pyrualean.object_state import ObjectState
from pyrualean.hosts.robodojo_sight import View


def static_landmarks(view, xyz, rc, visible):
    valid=visible & np.isfinite(xyz).all(1) & np.isfinite(rc).all(1)
    ids=np.flatnonzero(valid)
    if not len(ids):return dict(status='unknown',reason='no_static_landmarks')
    r,c,z=view.project(xyz[ids]);residual=np.linalg.norm(np.c_[r,c]-rc[ids],axis=1)
    ids=ids[(z>0)&(residual<=4.)]
    if not len(ids):return dict(status='unknown',reason='static_track_inconsistent')
    return dict(status='ok',reason=None,method='static_landmark_observation',
                inlier_indices=ids.tolist(),anchor_xyz_m=xyz[ids].tolist(),
                world_from_reference_world=np.eye(4).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();manifest=json.loads((a.input/'manifest.json').read_text());path=a.input/manifest['packet']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['sha256']
    with np.load(path) as d:video,poses,queries,k=d['video'],d['poses'],d['queries_rc'],d['intrinsic']
    views=[View(k,pose,video.shape[1:3]) for pose in poses];camera=manifest['camera'];steps=manifest['native_steps']
    memory=ObjectState();obj=memory.ensure('recorded');ids=[f'query-{i}' for i in range(len(queries))]
    obj['tracked_anchors']={camera:dict(reference_step=steps[0],step=steps[0],evidence_id='recorded',
        ids=ids,xyz_reference_m=np.full((len(queries),3),np.nan),pixels_rc=queries.copy(),
        visible=np.ones(len(queries),bool),rgb=video[0].copy(),view=views[0],reference_view=views[0],
        reference_pixels_rc=queries.copy(),allow_static=True)}
    primitives=NS(instance_geometry=memory,active_instance_id='recorded',temporal_device='cuda')
    old_view,old_pose=continuous.tools._view,continuous.pose_from_tracks
    continuous.tools._view=lambda camera,state:views[state['clip_index']]
    continuous.pose_from_tracks=static_landmarks
    result=dict(scope=__doc__,manifest=manifest,window_frames=16,query_count=len(queries),
                methods={},reports=[],limitations='Static-world callback only; no robot occlusion check for intermediate sensor packets.')
    try:
        for start in range(1,len(video),15):
            end=min(start+15,len(video));frames=[dict(native_step=steps[j],image_state=dict(clip_index=j),
                vision={camera:dict(color=video[j])}) for j in range(start,end)]
            reports=continuous.update_tracks(primitives,frames,open_hand=True)
            result['reports'].extend(reports)
            points=[]
            for report in reports:
                geometry=report.get('geometry',{})
                if geometry.get('status')!='ok':continue
                for i,xyz in zip(geometry['inlier_indices'],geometry['anchor_xyz_m']):
                    token=report['tracked_ids'][i]
                    index=ids.index(token)
                    points.append(dict(status='ok',xyz_m=xyz,query_rc=report['reference_pixels_rc'][i],
                        query_index=index, end_step=report['after_step'],
                        tracked_rc=obj['tracked_anchors'][camera]['pixels_rc'][index].tolist()))
            result['methods'][f'window_end_{steps[end-1]}']=points
            print(steps[start-1],steps[end-1],'static observed points',len(points),flush=True)
    finally:
        continuous.tools._view,continuous.pose_from_tracks=old_view,old_pose
    a.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
