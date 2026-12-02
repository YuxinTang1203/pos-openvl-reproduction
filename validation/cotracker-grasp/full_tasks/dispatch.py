"""Resume case pairs without restarting policies; keep GPU ownership checks."""
import argparse,concurrent.futures,json,os,subprocess,sys,threading,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--authorization',type=Path,required=True);p.add_argument('--runner',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--workers',type=int,default=8);p.add_argument('--max-active',type=int,default=4);a=p.parse_args()
sys.path.insert(0,str(a.root/'validation/transfer-study'))
from gpu_run import inventory,idle
original_auth=json.loads(a.authorization.read_text());allowed=original_auth['released_uuids']
(a.root/'queue').mkdir(exist_ok=True);(a.root/'outputs').mkdir(exist_ok=True)
plan=[]
for round_index in range(2):
 for task_index,(task,layouts) in enumerate([('stack_blocks',[46,23]),('insert_tubes',[0,54]),('hang_mugs',[2,0]),('press_by_number',[0,23])]):
  case=f'{task}-l{layouts[round_index]}'
  plan.append(dict(key=case,case=case,first_mode='prior' if (task_index+round_index)%2==0 else 'simple'))
base_pairs=len(plan)
recovery=a.root/'queue/recoveries.json'
if recovery.exists():plan+=json.loads(recovery.read_text())
(a.root/'queue/plan.json').write_text(json.dumps(plan,indent=2))
previous=json.loads((a.root/'queue/status.json').read_text()) if a.resume and (a.root/'queue/status.json').exists() else {}
lock=threading.Lock();active=dict(previous.get('active',{}));done=list(previous.get('completed',[]));claimed={x['gpu'] for x in active.values()}
for row in done:row.setdefault('key',row['case'])
finished={r['key'] for r in done}
reserved={r['pinned_gpu'] for r in plan if r.get('pinned_gpu') and r['key'] not in finished}
def status():
 modes={}
 for f in (a.root/'outputs').glob('*/*/*/scored.json'):
  r=json.loads(f.read_text());modes.setdefault(r['case'],set()).add(r['mode'])
 data=dict(time=time.time(),planned_pairs=base_pairs,planned_episodes=base_pairs*2,planned_operations=len(plan),
  finished_pairs=sum(len(v)==2 for v in modes.values()),finished_operations=len(done),active=active,completed=done,reserved_for_recovery=sorted(reserved))
 f=a.root/'queue/status.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(f)
def finish(row,gpu,result):
 with lock:
  claimed.remove(gpu);active.pop(row['key'],None);done.append(result)
  if row.get('pinned_gpu'):reserved.discard(row['pinned_gpu'])
  status()
def run(row):
 key=row['key'];gpu=None
 while gpu is None:
  with lock:
   if (a.root/'STOP').exists():return
   xml=subprocess.check_output(['nvidia-smi','-q','-x'],text=True)
   rows=inventory(xml,lambda pid:Path(f'/proc/{pid}').stat().st_uid)
   free=[g['uuid'] for g in rows if g['uuid'] in allowed and g['uuid'] not in claimed and idle(g,os.getuid())
         and (g['uuid']==row['pinned_gpu'] if row.get('pinned_gpu') else g['uuid'] not in reserved)]
   if free and len(claimed)<a.max_active:
    gpu=free[0];claimed.add(gpu);active[key]=dict(gpu=gpu,case=row['case'],first_mode=row['first_mode']);status()
  if gpu is None:time.sleep(20)
 auth=dict(original_auth,released_uuids=[gpu]);auth_file=a.root/'queue'/f'{key}-authorization.json';auth_file.write_text(json.dumps(auth,indent=2))
 started=time.time();print('START',key,gpu,row['first_mode'],row.get('only_mode','both'),flush=True)
 try:
  with (a.root/'queue'/f'{key}.log').open('w') as log:
   code=subprocess.call(['bash',str(a.runner),row['case'],row['first_mode'],str(auth_file),row.get('only_mode','both'),key],stdout=log,stderr=subprocess.STDOUT)
  result=dict(**row,gpu=gpu,exit_code=code,wall_s=time.time()-started)
 except Exception as exc:result=dict(**row,gpu=gpu,error=type(exc).__name__)
 finally:finish(row,gpu,result)
 print('DONE',key,result.get('exit_code'),flush=True)
def adopted(row):
 key=row['key'];details=active[key];pid=details.get('runner_pid');folder=a.root/'outputs'/key
 print('ADOPT',key,pid,details['gpu'],flush=True)
 while True:
  alive=False
  if pid:
   try:
    proc=Path(f'/proc/{pid}');cmd=(proc/'cmdline').read_bytes().split(b'\0')
    alive=(proc.stat().st_uid==os.getuid() and str(folder).encode() in cmd and (proc/'stat').read_text().split()[2]!='Z')
   except OSError:pass
  if not alive:break
  time.sleep(5)
 scored=[json.loads(f.read_text()) for f in folder.glob('*-s0/*/scored.json')]
 expected=1 if row.get('only_mode') else 2
 result=dict(**row,gpu=details['gpu'],adopted=True,exit_code=0 if len(scored)==expected and all(r.get('valid_episode') for r in scored) else 1)
 finish(row,details['gpu'],result);print('DONE_ADOPTED',key,result['exit_code'],flush=True)
adopted_cases=set(active)
with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
 futures=[pool.submit(adopted,row) for row in plan if row['key'] in adopted_cases]
 futures+=[pool.submit(run,row) for row in plan if row['key'] not in adopted_cases|finished]
 for future in futures:future.result()
print('SUITE_COMPLETE',len(done),flush=True)
