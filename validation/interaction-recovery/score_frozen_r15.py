"""Independent adjudication of the fixed r15 positive/negative simulator replays."""
import json
from pathlib import Path
import numpy as np
from score_official import records
from run_official import write
ROOT=Path(__file__).resolve().parents[2]
reference=ROOT/'outputs/generic-interaction-loop-r15/placement-0/stack_blocks-46/local'
ref_frames={r['step']:r for r in records(reference/'bench/native-feedback-truth.jsonl')}
ref_calls=[r for r in records(reference/'calls.jsonl') if r['index']<=198 and r.get('stateful') and r.get('env_steps')]
rows=[]
for mode,name in [('positive','frozen-r15-identity-v1'),('empty','frozen-r15-identity-v1'),('wrong','frozen-r15-wrong-v2')]:
 p=ROOT/'outputs'/name/'stack_blocks-46'/mode
 report=json.loads((p/'frozen-result.json').read_text());reading=report['verification']
 frames={r['step']:r for r in records(p/'bench/native-feedback-truth.jsonl')}
 before,after=frames[reading['preclose_native_step']],frames[reading['after_native_step']]
 delta={k:(np.subtract(after['positions'][k],v)*1000).tolist() for k,v in before['positions'].items()}
 row=dict(mode=mode,online_status=reading['status'],holding=reading['gripper_holding'],
          terminal_reached=report['terminal_reached'],finish=report['finish'],
          object_displacement_mm=delta,last_native_step=max(frames),
          physical_steps_after_verification=max(frames)-reading['after_native_step'])
 if mode=='positive':
  row['same_commands']=all(a['tool']==b['tool'] and a['kwargs']==b['kwargs'] for a,b in zip(report['commands'],ref_calls)) and len(report['commands'])==len(ref_calls)
  row['max_joint_difference_from_r15']=float(max(np.max(np.abs(np.subtract(frames[s]['joints'][a],ref_frames[s]['joints'][a]))) for s in frames for a in ('left','right')))
  row['passed']=bool(row['same_commands'] and row['max_joint_difference_from_r15']==0 and delta['block_2'][2]>=50 and np.linalg.norm(delta['block_0'])<=5 and report['terminal_reached'] and report['finish']['status']=='success' and row['physical_steps_after_verification']==0)
 elif mode=='empty':
  row['passed']=bool(not reading['gripper_holding'] and all(np.linalg.norm(d)<1 for d in delta.values()) and not report['terminal_reached'] and reading['status']!='confirmed')
 else:
  row['passed']=bool(reading['gripper_holding'] and delta['block_1'][2]>=50 and np.linalg.norm(delta['block_2'])<1 and reading['status']=='stationary' and not report['terminal_reached'])
 rows.append(row)
write(ROOT/'outputs/frozen-r15-identity-v1/acceptance.json',{'scope':'controlled fixed native trajectory and frozen r15 perception outputs; not autonomous pipeline validation','trials':rows,'all_passed':all(r['passed'] for r in rows)})
print(json.dumps(rows,indent=2))
assert all(r['passed'] for r in rows)
