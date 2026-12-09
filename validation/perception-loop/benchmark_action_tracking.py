"""Run completed action clips through production tracking and ObjectState.

Each action sees only RGB available at its public sensor checkpoint. There is
no future-action lookahead, simulator truth, object mesh or depth input.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from pyrualean.continuous_observation import update_tracks
from pyrualean.cotracker_tracking import track_clip
from pyrualean.hosts import robodojo_tools as tools
from pyrualean.object_state import ObjectState
from replay_continuous_observation import image_state

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'transfer-study'))
from common import lk_track, sha256, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,type=Path)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    manifest=json.loads((a.dataset/'manifest.json').read_text())
    result=dict(scope=__doc__,manifest_sha256=sha256(a.dataset/'manifest.json'),
                checkpoint_sha256=sha256(a.checkpoint),clips=[])
    for clip in manifest['clips']:
        assert sha256(a.dataset/clip['packet'])==clip['sha256']
        with np.load(a.dataset/clip['packet']) as data:
            video=data['video']
        states={}
        for path in (Path(clip['episode'])/'openvl_visual').glob('visual_history_state*.json'):
            item=json.loads(path.read_text())
            if item.get('relation')=='returned_action_observation':
                states[item['environment_steps']]=image_state(item['value'])
        steps=clip['native_steps'];camera=clip['camera'];start=steps[0]
        checkpoints=[s for s in steps[1:] if s in states]
        queries=np.asarray(clip['queries_rc'])
        row=dict(id=clip['id'],queries_rc=queries.tolist(),anchor_xyz_m=clip['anchor_xyz_m'],
                 checkpoints=checkpoints,models={})
        for name in ('lk','cotracker3'):
            memory=ObjectState()
            points=[dict(status='ok',geometry_kind='point',xyz_m=xyz,cameras=[camera],source_rc=rc)
                    for xyz,rc in zip(clip['anchor_xyz_m'],clip['queries_rc'],strict=True)]
            memory.retain_anchors('recorded-instance',dict(constraints=points),
                {camera:dict(rgb=video[0],view=tools._view(camera,states[start]))},start,clip['sha256'])
            primitives=SimpleNamespace(instance_geometry=memory,active_instance_id='recorded-instance',temporal_device='cuda')
            anchors=memory.records['recorded-instance']['tracked_anchors'][camera]
            ids=np.array([int(value.rsplit(':',1)[1]) for value in anchors['ids']])
            xy=np.zeros((len(video),len(queries),2));visible=np.zeros(xy.shape[:2],bool)
            xy[0]=queries[:,::-1];visible[0,ids]=True
            reports=[];previous=start;began=time.monotonic()
            for end in checkpoints:
                active=ids[anchors['visible']];first=anchors['step']-start
                capture={}
                def tracker(images,seeds,**kwargs):
                    assert np.array_equal(images,video[first:end-start+1])
                    if name=='lk':
                        predicted,shown=lk_track(images,seeds[:,::-1])
                    else:
                        predicted,shown=track_clip(images,seeds,checkpoint=a.checkpoint,device='cuda')
                    capture.update(xy=predicted,visible=shown)
                    return predicted,shown
                frames=[dict(native_step=s,image_state=states.get(s,{}),vision={camera:dict(color=video[s-start])})
                        for s in range(previous+1,end+1)]
                reports.extend(update_tracks(primitives,frames,open_hand=False,tracker=tracker))
                # Match the controller's post-action invalidation: an older
                # successful pose must not masquerade as this action's result.
                memory.invalidate_motion('recorded-instance',end)
                if capture:
                    xy[first:end-start+1,active]=capture['xy']
                    visible[first:end-start+1,active]=capture['visible']
                previous=end
            if name=='cotracker3':torch.cuda.synchronize()
            row['models'][name]=dict(xy=xy.tolist(),visible=visible.tolist(),seconds=time.monotonic()-began,
                runtime_reports=reports,final_measurement=memory.latest('recorded-instance','visible:tracked',steps[-1]))
            print(clip['id'],name,'checkpoints',checkpoints,'end visible',int(visible[-1].sum()),flush=True)
        result['clips'].append(row)
        write_json(a.out,result)


if __name__=='__main__':
    main()
