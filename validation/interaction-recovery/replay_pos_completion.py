import os,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
from pyrualean.progress_lite import ProgressLiteHarness
from pyrualean.arms import ArmResult
from pyrualean.openai_runtime import image_part
from pyrualean.openai_stream import streaming_transport
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'outputs/pos-completion-review-complete-trace'
CASES=[('original',1),('original',5),('original',12),('original',14),('original',24),('original',27),('retained',16)]
EP={'original':ROOT/'outputs/simple-transfer-v1/stack46/stack_blocks-46/simple','retained':ROOT/'outputs/result-perception-v1/stack46/stack_blocks-46/simple'}
post=streaming_transport(os.environ['OPENAI_API_KEY'],lambda *a,**kw:None)
results=[]
for episode,step in CASES:
 path=OUT/f'{episode}-{step}';path.mkdir(exist_ok=True,parents=True)
 cache=path/'result.json'
 if cache.exists() and json.loads(cache.read_text()).get('calls',0)>0:results.append(json.loads(cache.read_text()));continue
 p=EP[episode];images={c:(p/'steps'/f'{step:04d}'/(c+'.png')).read_bytes() for c in ('cam_head','cam_left_wrist','cam_right_wrist')}
 h=ProgressLiteHarness(SimpleNamespace(arm='cells',workspace=path/'workspace'),{'kind':'pos_progress_lite','repair_attempts':0},'Place the light-grain wooden block on top of the purple block, release it and withdraw the gripper, leaving it stably supported. This local goal does not require moving the white block.',initial_images=images)
 snapshot=0;records=[]
 for line in (p/'calls.jsonl').read_text().splitlines():
  r=json.loads(line)
  if r.get('stateful') and r.get('ok'):snapshot+=1
  if snapshot>step:break
  if r.get('tool') in ('move_to','move_pose','home','grip','locate','locate_mask'):
   records.append({k:r.get(k) for k in ('index','tool','kwargs','summary','ok')})
 # Discard image/mask arrays, retain original public returned geometry and action feedback.
 for r in records:
  if isinstance(r.get('kwargs'),dict):r['kwargs']={k:v for k,v in r['kwargs'].items() if k not in ('mask_rle','mask')}
 (path/'public-trace.json').write_text(json.dumps(records[-18:],indent=2))
 h.evidence['obs-0']['text']=json.dumps({'tool':'archived_public_observations','actions':records[-18:]})
 calls=[];finished=[]
 def ask(**kw):
  content=[{'type':'text','text':kw['prompt']+'\nRequired response schema: '+json.dumps(h.response_schema(kw['role']))+'\nInput: '+json.dumps(kw['payload'])}]
  for ref,b in kw['images']:content.extend([{'type':'text','text':'Image evidence ID: '+ref},image_part(b)])
  body={'model':os.environ['PYRUALEAN_MODEL'],'temperature':0,'max_tokens':4096,'enable_thinking':False,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_object'},'messages':[{'role':'user','content':content}]}
  start=time.monotonic();status,response=post(os.environ['PYRUALEAN_BASE_URL'].rstrip('/')+'/chat/completions',body,90)
  if status!=200:raise RuntimeError(f'HTTP {status}')
  raw=response['choices'][0]['message']['content'].strip()
  if raw.startswith('```'):raw='\n'.join(raw.splitlines()[1:-1])
  value=json.loads(raw);calls.append({'role':kw['role'],'response':value,'seconds':time.monotonic()-start})
  (path/'responses.json').write_text(json.dumps(calls,indent=2))
  return value
 def finish(args):finished.append(args);return ArmResult({'ok':True})
 h.execute_finish({'status':'success','summary':'Request independent outcome review'},finish)
 h.before_request(ask)
 row={'episode':episode,'step':step,'finished':bool(finished),'harness_status':h.last_status,'directive':h.directive,'calls':len(calls),'images':{c:hashlib.sha256(b).hexdigest() for c,b in images.items()},'model':os.environ['PYRUALEAN_MODEL']}
 cache.write_text(json.dumps(row,indent=2));results.append(row)
 (OUT/'results.json').write_text(json.dumps(results,indent=2));print(episode,step,row['finished'],row['harness_status'],flush=True)
