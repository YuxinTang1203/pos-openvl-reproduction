"""Replay frozen neural output through the production single-state update.

Inputs are RGB, accepted runtime anchors and public robot sensor readings.
No simulator pose, mesh, depth or evaluation labels enter this replay.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pyrualean.continuous_observation import update_tracks
from pyrualean.hosts import robodojo_tools as tools
from pyrualean.object_state import ObjectState


def image_state(public):
    state={}
    for arm in ('left','right'):
        state[arm+'_arm_joint_state']=public[arm]['joints']
        state[arm+'_ee_pose']=public[arm]['eef_pos']+public[arm]['eef_quat']
        state[arm+'_ee_joint_state']=public[arm]['gripper']
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads((a.dataset/'manifest.json').read_text())
    inference=json.loads(a.report.read_text())
    output=[]
    for clip,prediction in zip(manifest['clips'],inference['clips'],strict=True):
        assert clip['id']==prediction['id']
        states={}
        for path in (Path(clip['episode'])/'openvl_visual').glob('visual_history_state*.json'):
            item=json.loads(path.read_text())
            if item.get('relation')=='returned_action_observation':
                states[item['environment_steps']]=image_state(item['value'])
        start,end=clip['native_steps'][0],clip['native_steps'][-1]
        if start not in states or end not in states:
            output.append(dict(id=clip['id'],status='unknown',reason='endpoint_public_state_unavailable'))
            continue
        with np.load(a.dataset/clip['packet']) as data:
            video=data['video']
        memory=ObjectState()
        camera=clip['camera']
        points=[dict(status='ok',geometry_kind='point',xyz_m=xyz,cameras=[camera],source_rc=rc)
                for xyz,rc in zip(clip['anchor_xyz_m'],clip['queries_rc'],strict=True)]
        memory.retain_anchors('recorded-instance',dict(constraints=points),
            {camera:dict(rgb=video[0],view=tools._view(camera,states[start]))},start,clip['sha256'])
        primitives=SimpleNamespace(instance_geometry=memory,active_instance_id='recorded-instance')
        def replay_tracker(images,seeds,**kwargs):
            assert np.array_equal(images,video)
            queries=np.asarray(prediction['queries_rc'])[:,::-1]
            distances=np.linalg.norm(seeds[:,None,:]-queries[None,:,:],axis=2)
            indices=distances.argmin(1)
            assert np.all(distances[np.arange(len(seeds)),indices]<1e-6)
            model=prediction['models']['cotracker3']
            return np.asarray(model['xy'])[:,indices].copy(),np.asarray(model['visible'],bool)[:,indices].copy()
        frames=[dict(native_step=step,image_state=states.get(step,{}),vision={camera:dict(color=rgb)})
                for step,rgb in zip(clip['native_steps'][1:],video[1:],strict=True)]
        reports=update_tracks(primitives,frames,open_hand=False,tracker=replay_tracker)
        reading=memory.latest('recorded-instance','visible:tracked',end)
        output.append(dict(id=clip['id'],reports=reports,measurement=reading))
    a.out.write_text(json.dumps(dict(scope=__doc__,clips=output),indent=2,allow_nan=False)+'\n')
    print([(r['id'],r.get('measurement',{}).get('status') if r.get('measurement') else r.get('reason')) for r in output])


if __name__=='__main__':
    main()
