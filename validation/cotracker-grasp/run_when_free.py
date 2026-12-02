"""Wait for the explicitly released physical GPU, then hold its cooperative lock."""
import argparse,fcntl,json,os,pwd,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
import xml.etree.ElementTree as ET

p=argparse.ArgumentParser();p.add_argument('--uuid',required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--authorization-text',default='User: 等 1 卡 跑完 就可以跑了')
p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
lockdir=Path('/tmp')/f'perception-gpu-locks-{os.getuid()}';lockdir.mkdir(exist_ok=True,mode=0o700)
start=time.monotonic()
while True:
 if time.monotonic()-start>3600:raise TimeoutError('No released GPU after one hour')
 with (lockdir/a.uuid).open('w') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:time.sleep(10);continue
  xml=subprocess.check_output(['nvidia-smi','-q','-x'],text=True)
  g=next(g for g in ET.fromstring(xml).findall('gpu') if g.findtext('uuid')==a.uuid)
  rows=[]
  for q in g.findall('./processes/process_info'):
   pid=int(q.findtext('pid'))
   try:uid=Path(f'/proc/{pid}').stat().st_uid
   except OSError:uid=None
   rows.append(dict(pid=pid,type=q.findtext('type'),uid=uid))
  available=all(x['uid']==os.getuid() and x['type']=='G' for x in rows)
  state=dict(state='admitted' if available else 'waiting_for_gpu',time=datetime.now(timezone.utc).isoformat(),
   uuid=a.uuid,processes=rows,user=pwd.getpwuid(os.getuid()).pw_name,
   authorization=a.authorization_text,waited_s=round(time.monotonic()-start))
  (a.out/'status.json').write_text(json.dumps(state,indent=2))
  if available:
   (a.out/'admission.xml').write_text(xml)
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.uuid,OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
   cmd=a.command[1:] if a.command[:1]==['--'] else a.command
   code=subprocess.call(cmd,env=env)
   state.update(state='complete' if code==0 else 'failed',exit_code=code)
   (a.out/'status.json').write_text(json.dumps(state,indent=2));raise SystemExit(code)
 if time.monotonic()-start>3600:raise TimeoutError('No released GPU after one hour')
 time.sleep(10)
