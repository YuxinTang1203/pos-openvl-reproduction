"""Bounded case-pair queue, with live UID checks and existing per-job GPU locks."""
import argparse,concurrent.futures,json,os,subprocess,sys,threading,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--authorization',type=Path,required=True);p.add_argument('--runner',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(a.root/'validation/transfer-study'))
from gpu_run import inventory,idle
original_auth=json.loads(a.authorization.read_text());allowed=original_auth['released_uuids']
(a.root/'queue').mkdir(exist_ok=True);(a.root/'outputs').mkdir(exist_ok=True)
plan=[]
for round_index in range(2):
 for task_index,(task,layouts) in enumerate([('stack_blocks',[46,23]),('insert_tubes',[0,54]),('hang_mugs',[2,0]),('press_by_number',[0,23])]):
  plan.append(dict(case=f'{task}-l{layouts[round_index]}',first_mode='prior' if (task_index+round_index)%2==0 else 'simple'))
(a.root/'queue/plan.json').write_text(json.dumps(plan,indent=2))
lock=threading.Lock();claimed=set();active={};done=[]
def status():
 data=dict(time=time.time(),planned_pairs=len(plan),planned_episodes=2*len(plan),finished_pairs=len(done),active=active,completed=done)
 f=a.root/'queue/status.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(f)
def run(row):
 gpu=None
 while gpu is None:
  with lock:
   if (a.root/'STOP').exists():return
   xml=subprocess.check_output(['nvidia-smi','-q','-x'],text=True)
   rows=inventory(xml,lambda pid:Path(f'/proc/{pid}').stat().st_uid)
   free=[g['uuid'] for g in rows if g['uuid'] in allowed and g['uuid'] not in claimed and idle(g,os.getuid())]
   if free:
    gpu=free[0];claimed.add(gpu);active[row['case']]=dict(gpu=gpu,first_mode=row['first_mode']);status()
  if gpu is None:time.sleep(20)
 auth=dict(original_auth,released_uuids=[gpu]);auth_file=a.root/'queue'/f"{row['case']}-authorization.json";auth_file.write_text(json.dumps(auth,indent=2))
 started=time.time();print('START',row['case'],gpu,row['first_mode'],flush=True)
 try:
  with (a.root/'queue'/f"{row['case']}.log").open('w') as log:
   code=subprocess.call(['bash',str(a.runner),row['case'],row['first_mode'],str(auth_file)],stdout=log,stderr=subprocess.STDOUT)
  result=dict(**row,gpu=gpu,exit_code=code,wall_s=time.time()-started)
 except Exception as exc:result=dict(**row,gpu=gpu,error=type(exc).__name__)
 finally:
  with lock:
   claimed.remove(gpu);active.pop(row['case'],None);done.append(result);status()
 print('DONE',row['case'],result.get('exit_code'),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 futures=[pool.submit(run,row) for row in plan]
 for future in futures:future.result()
print('SUITE_COMPLETE',len(done),flush=True)
