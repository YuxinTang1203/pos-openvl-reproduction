"""Real-model PoS completion review on recorded public RGB/actions, blind IDs.

No simulator truth is loaded. This is audit replay, not an online policy task.
"""
import argparse,io,json,os,time,hashlib,sys,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from pyrualean.arms import ArmResult
from pyrualean.progress_lite import ProgressLiteHarness
from pyrualean.completion_evidence import motion_receipts
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.openai_runtime import _Transcript,_resize_png,httpx_transport,parse_harness_payload
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--reports',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--model-seed',type=int,default=1700);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
if os.environ.get('PYRUA_REPLAY_DEBUG')=='1':
 def debug_trace(frame,event,arg):
  if event=='exception' and isinstance(arg[1],AttributeError) and ('pyrualean' in frame.f_code.co_filename or 'replay_completion' in frame.f_code.co_filename):
   traceback.print_exception(*arg)
  return debug_trace
 sys.settrace(debug_trace)

os.environ.update(PYRUA_COHERENT_COMPLETION='1',PYRUA_RETAIN_CAMERA_EVIDENCE='1')
transport=httpx_transport(os.environ['OPENAI_API_KEY']);base=os.environ['PYRUALEAN_BASE_URL'].rstrip('/')
if not base.endswith('/v1'):base+='/v1'
rows=[];mapping=[]
# Labels/condition names are evaluator-only; neither enters the model input.
source_reports=json.loads(a.reports.read_text())['rows']
for sample_index,name in enumerate(('normal','open_gripper_control','release_during_lift')):
 folder=a.out/f'case-{sample_index}';folder.mkdir();packet=a.root/name/'multiview.npz'
 with np.load(packet) as x:d={k:x[k] for k in x.files}
 actions=json.loads((packet.parent/'actions.json').read_text())
 close=next(x for x in actions if x['tool']=='grip');first=int(d['motion_start'])-int(close['steps'])
 j0=d['all_joints'][first,0];j1=d['all_joints'][-1,0]
 delta=(kin.fk('left',j1)[:3,3]-kin.fk('left',j0)[:3,3]).tolist()
 motion=next(x['reports']['cotracker3'] for x in source_reports if x['id']==name)
 latest_grip=[x for x in actions if x['tool']=='grip'][-1]['result']
 receipt=motion_receipts([dict(instance_id='instance-1',target='wooden block with light grain texture',arm='left',status=motion['status'],
  selected_motion=motion,gripper_holding=latest_grip.get('holding'),evidence=dict(tcp_delta_m=delta),preclose_native_step=first,after_native_step=len(d['rgb'])-1)])
 images=[]
 for index,phase in [(first,'before_close'),(len(d['rgb'])-1,'after_lift')]:
  for camera in ('cam_head','cam_left_wrist'):
   camera_index=list(d['cameras']).index(camera);buf=io.BytesIO();Image.fromarray(d['rgb'][index,camera_index]).save(buf,format='PNG')
   images.append((f'{camera}.{phase}.png',buf.getvalue()))
 kit=SimpleNamespace(arm='cells',workspace=folder/'workspace')
 h=ProgressLiteHarness(kit,{'kind':'pos_progress_lite','repair_attempts':1},
   'Grasp the wooden block with light grain texture, lift it about 7 cm without changing XY or orientation, and retain that same object in the gripper. Verify the result, report and finish.')
 h.sequence=1;h.motion_epoch=1
 public=dict(interaction_evidence=receipt,recorded_public_actions=actions,final_gripper_opening=float(d['openings'][-1,0]),
             measurement_scope='TCP delta from recorded measured joints; object motion from fallible RGB tracker, not object pose truth.')
 records=[dict(index=i,tool=x['tool'],kwargs=x['input'],summary=x['result'],error=None,stateful=True) for i,x in enumerate(actions)]
 h._observe('recorded_short_lift',public,records,images)
 for ref,item in h.evidence.items():
  if item['type']!='image':continue
  label=item['label'];camera=label.split('.')[0];current='after_lift' in label
  item.update(current_eligible=current,historical_eligible=True,openvl_source=dict(camera=camera,is_original_camera_frame=True,current_camera_pixels=current,phase='after_lift' if current else 'before_close'))
 finished=[];h.execute_finish({'status':'success','summary':'Review the requested grasp and short lift'},lambda args:finished.append(args) or ArmResult({'ok':True}))
 calls=[];deadline=time.monotonic()+180
 def model_call(*,role,prompt,payload,images=()):
  left=deadline-time.monotonic()
  if left<=1:return None
  transcript=_Transcript(folder/'model'/f'request-{len(calls)}')
  transcript.add(dict(role='system',content=prompt+'\nReturn your JSON object in submit_harness_state.payload.'))
  transcript.add(dict(role='user',content=json.dumps(payload,ensure_ascii=False,default=str)+'\nAttached image labels: '+json.dumps([r for r,_ in images])),
                 [(ref,_resize_png(data,512)[0]) for ref,data in images])
  body=dict(model='qwen3.8-flash',messages=transcript.messages,tools=[dict(type='function',function=dict(name='submit_harness_state',parameters=dict(type='object',properties=dict(payload=h.response_schema(role)),required=['payload'],additionalProperties=False)))],
      tool_choice=dict(type='function',function=dict(name='submit_harness_state')),parallel_tool_calls=False,max_tokens=4096,seed=a.model_seed,temperature=0.,enable_thinking=False,chat_template_kwargs=dict(enable_thinking=False))
  started=time.monotonic();response=None;error=None
  try:
   status,response=transport(base+'/chat/completions',body,min(45.,left))
   if status!=200:raise RuntimeError('HTTP '+str(status))
   result,form=parse_harness_payload(response)
  except Exception as exc:
   result=None;form='error';error=type(exc).__name__
  record=dict(role=role,payload=payload,prompt=prompt,messages=transcript.recorded,response=response,form=form,error=error,wall_s=time.monotonic()-started)
  calls.append(record)
  with (folder/'calls.jsonl').open('a') as stream:stream.write(json.dumps(record,default=str)+'\n')
  print('case',sample_index,role,form,'seconds',round(record['wall_s'],2),flush=True)
  return result
 h.before_request(model_call)
 events=[json.loads(l) for l in (h.directory/'events.jsonl').read_text().splitlines()]
 reviews=[e for e in events if e['event']=='progress_completion_audit']
 row=dict(id=f'case-{sample_index}',approved=bool(finished),status=h.last_status,belief=h.belief,review=reviews[-1] if reviews else None,
          model_calls=len(calls),source_packet_sha256=hashlib.sha256(packet.read_bytes()).hexdigest())
 rows.append(row);mapping.append(dict(id=row['id'],condition=name))
 (a.out/'comparison.json').write_text(json.dumps(dict(scope='Recorded public-evidence audit replay using real model; not online policy success. Labels never supplied to the model.',model_seed=a.model_seed,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows),indent=2))
 (a.out/'evaluator-mapping.json').write_text(json.dumps(mapping,indent=2))
 print('RESULT',row['id'],row['approved'],row['status'],flush=True)
