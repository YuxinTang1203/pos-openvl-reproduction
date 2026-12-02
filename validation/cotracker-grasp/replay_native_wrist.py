"""Replay the actual selected_motion entry with automatic pre-close view selection."""
import argparse,json,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.lift_tracking import selected_motion

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--sam-checkpoint',required=True);p.add_argument('--checkpoint',required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
sam=LocalSam3(a.sam_checkpoint,cuda_device=0);primitives=SimpleNamespace(sam3_client=sam)
os.environ.update(PYRUA_LIFT_VIEW='auto',PYRUA_PRECLOSE_SEEDING='1',PYRUA_COTRACKER_CHECKPOINT=a.checkpoint,PYRUA_COTRACKER_DEVICE='cuda')
rows=[]
for packet in sorted(a.root.glob('*/multiview.npz')):
    with np.load(packet) as x:d={k:x[k] for k in x.files}
    close=next(x for x in json.loads((packet.parent/'actions.json').read_text()) if x['tool']=='grip')
    start=int(d['motion_start'])-int(close['steps']);observations=[]
    for i in range(start,len(d['rgb'])):
        state={}
        for side,j in zip(('left','right'),d['all_joints'][i],strict=True):
            f=kin.fk(side,j)
            state.update({f'{side}_arm_joint_state':j,
                f'{side}_ee_joint_state':float(d['openings'][i,('left','right').index(side)]),
                f'{side}_ee_pose':[*f[:3,3],*kin.quat_wxyz(f[:3,:3])]})
        observations.append(dict(state=state,vision={str(cam):dict(color=d['rgb'][i,c]) for c,cam in enumerate(d['cameras'])}))
    target=SimpleNamespace(query='wooden block with light grain texture',surface=d['surface'],top_z=float(d['top_z']),
                           camera='cam_head',center=d['surface'].mean(axis=0))
    reports={}
    for backend in ('lk','cotracker3'):
        os.environ['PYRUA_LIFT_TRACKER']=backend
        reports[backend]=selected_motion(primitives,target,str(d['arm']),observations,motion_start=int(close['steps']))
        print(packet.parent.name,backend,reports[backend].get('camera'),reports[backend]['status'],flush=True)
    label=next(x['label'] for x in json.loads((a.root/'labels.json').read_text())['samples'] if x['id']==packet.parent.name)
    rows.append(dict(id=packet.parent.name,label=label,reports=reports))
    (a.out/'comparison.json').write_text(json.dumps(dict(rows=rows,scope='Actual native verifier entry on recorded synchronized observations; no policy task run.'),indent=2))
