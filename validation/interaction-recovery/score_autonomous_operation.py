"""Offline truth scoring. Never imported by the local policy."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyrualean.hosts.robodojo_kinematics import rot_from_quat


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def score(root):
    protocol=json.loads((root/'protocol.json').read_text())
    p=root/'stack_blocks-46'/protocol['case']
    result=json.loads((p/'result.json').read_text())
    frames=records(p/'bench/native-feedback-truth.jsonl')
    if not frames:
        return {'trial':root.name,'status':result['status'],'error':result.get('error')}
    first,last=frames[0],frames[-1]
    positions=last['positions']
    events=records(p/'observation_phases/events.jsonl')
    runtime=records(p/'openai_events.jsonl')
    steps=last['step']
    branches=[e['report'] for e in events if e.get('type')=='scene_adaptation']
    constraints=[e['report'] for e in events if e.get('type')=='operation_constraint']
    feedback=[e for e in events if e.get('type')=='interaction_perception']
    row={'trial':root.name,'case':protocol['case'],'start_held':protocol.get('start_held',False),
         'status':result['status'],'finish':result.get('finish'),'steps':steps,
         'policy_wall_s':result.get('policy_wall_s'),'model_calls':sum(e['type']=='request_start' for e in runtime),
         'branches':branches,'constraints':constraints,
         'identity_reports':[{'status':e['status'],'target':e.get('target'),'step':e.get('after_native_step'),
                              'reason':e.get('selected_motion',{}).get('reason')} for e in feedback]}
    if protocol['case']=='occluded':
        lifts={name:(positions[name][2]-xyz[2])*1000 for name,xyz in first['positions'].items()}
        row.update(lifts_mm=lifts,local_physical_goal=bool(lifts['block_2']>=45 and
                   all(abs(v)<3 for k,v in lifts.items() if k!='block_2')))
    else:
        delta=np.subtract(positions['block_2'],positions['block_0'])
        # Official fixture cubes have 30 mm edges, scorer-only dimensions.
        extents=[.015*np.abs(rot_from_quat(last['orientations'][key])[1,:]).sum()
                 for key in ('block_2','block_0')]
        gap=(abs(delta[1])-sum(extents))*1000
        movement=max(np.linalg.norm(np.subtract(f['positions']['block_0'],first['positions']['block_0']))
                     for f in frames)*1000
        row.update(face_gap_mm=float(gap),alignment_x_mm=float(abs(delta[0])*1000),
                   reference_max_motion_mm=float(movement),relative_z_mm=float(delta[2]*1000),
                   local_physical_goal=bool(0<=gap<=5 and abs(delta[0])*1000<=4 and movement<=3 and abs(delta[2])*1000<=3))
    row['planner_confirmed_local_goal']=bool(result.get('finish') and result['finish']['status']=='success')
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args()
    rows=[]
    for trial in sorted(a.root.iterdir()):
        if not (trial/'protocol.json').exists(): continue
        protocol=json.loads((trial/'protocol.json').read_text())
        if 'case' not in protocol:continue
        if (trial/'stack_blocks-46'/protocol['case']/'result.json').exists():rows.append(score(trial))
    (a.root/'autonomous-results.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k not in ('branches','constraints','identity_reports','finish')} for r in rows],indent=2))
