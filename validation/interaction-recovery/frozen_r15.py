"""Controlled replay of r15 native commands and measured target, not autonomous success."""
import os,sys,json,hashlib,shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
REPO=Path(__file__).resolve().parents[2]
if os.environ.get('FROZEN_IDENTITY_SOURCE'):sys.path.insert(0,os.environ['FROZEN_IDENTITY_SOURCE'])
from run_official import prepare,run,write,read
from score_official import records
REFERENCE=REPO/'outputs/generic-interaction-loop-r15/placement-0/stack_blocks-46/local'

def fixture(kit,out):
 from pycocotools.mask import decode
 from pyrualean import sam3_grasp
 from pyrualean.hosts import robodojo_tools as tools,robodojo_sight as sight,robodojo_kinematics as kin
 from pyrualean.interaction_perception import CloseObservation
 from pyrualean.interaction_state import InteractionState
 from pyrualean.interaction_loop import InteractionPending
 mode=out.name; arm='right' if mode=='wrong' else 'left'; recovery=kit.general_harness.interaction_recovery;loop=recovery.loop
 primitives=recovery.perception.primitives
 # Reconstruct the frozen r15 RGB-derived template. Only robot joints, never
 # evaluator object positions, are read from the recorded frame ledger.
 es=records(REFERENCE/'observation_phases/events.jsonl')
 selected=next(e['report'] for e in es if e.get('type')=='interaction_loop' and e['report']['reason']=='prepared')
 measured=next(e['report'] for e in es if e.get('type')=='scene_adaptation' and e['report'].get('status')=='measured')
 binding=selected['binding'];data=read(REFERENCE/'openvl_visual'/f"{binding['binding_id']}.json")
 mask=decode({'size':[data['orig_img_h'],data['orig_img_w']], 'counts':data['pred_masks'][binding['candidate_number']-1]}).astype(bool)
 rr,cc=np.nonzero(mask);xy,valid=sight.head_view().on_plane(rr,cc,selected['target_geometry']['top_z_m'])
 surface=np.column_stack((xy[valid],np.full(valid.sum(),selected['target_geometry']['top_z_m'])))
 joints={e['step']:e['joints'] for e in records(REFERENCE/'bench/native-feedback-truth.jsonl')}
 first,last=(kin.fk('left',joints[s]['left']) for s in (23,54));rotation=last[:3,:3]@first[:3,:3].T
 center=np.asarray(selected['target_geometry']['center_xyz_m'])
 surface=(surface-center)@rotation.T+np.asarray(measured['center_xyz_m'])
 target=sam3_grasp.GraspTarget(selected['description']['target'],'cam_head',100,
                tuple(measured['center_xyz_m']),float(surface[:,2].max()),surface,views=2)
 trace=[];start=None;gripped=None;staging=None;offset=None;verification=None;commands=[];post_terminal_actions=0
 for row in records(REFERENCE/'calls.jsonl'):
  if row['index']>198:break
  if not row.get('stateful') or not row.get('env_steps'):continue
  name,kwargs=row['tool'],dict(row['kwargs']);idx=row['index']
  if idx>=188:kwargs['arm']=arm
  if idx==188:
   staging=tools._obs(primitives)
   if mode=='empty':offset=np.array([.08,0.,0.])
   elif mode=='wrong':
    # Fault injection selects a DIFFERENT instance using RGB geometry, while
    # the verifier remains bound to the original wooden target.
    raw=kit.robo._backend.execute_tool('locate',{'text_prompt':'the white block','camera':'cam_head'})
    raw=getattr(raw,'result',raw); raw=raw.get('log',{}).get('result',raw)
    if not raw.get('found') or raw.get('center_xyz') is None:raise RuntimeError('Negative fixture cannot locate white block')
    contact=np.asarray(raw['center_xyz']);contact[2]=max(contact[2],.780)
    offset=contact-np.asarray(kwargs['xyz'])
    extra={**kwargs,'xyz':[float(contact[0]),float(contact[1]),.90]}
    kit.robo._stateful('move_pose',extra,lambda p:p)
  if offset is not None and name=='move_pose' and idx>=188:kwargs['xyz']=(np.asarray(kwargs['xyz'])+offset).tolist()
  if idx==193:
   start=CloseObservation(kit.robo.state().arm(arm),primitives.env.get_status()['step'],target,staging,tools._obs(primitives))
  previous=getattr(primitives,'contact_frame',None)
  if idx in (193,198):primitives.contact_frame=lambda obs:trace.append(obs)
  try:payload=kit.robo._stateful(name,kwargs,lambda p:p)
  finally:primitives.contact_frame=previous
  commands.append({'reference_call':idx,'tool':name,'kwargs':kwargs,'native_step':primitives.env.get_status()['step']})
  if idx==193:gripped=payload
  if idx==198:
   # Recognition sees exactly the frozen target and fresh RGB for this trajectory.
   recovery.perception.active_view=None
   recovery.perception.closed[arm]=(start,bool(gripped.get('holding')),'set_gripper')
   recovery.perception.closure_frames[arm]=()
   result=SimpleNamespace(**{'truncated':False,**payload})
   verification=recovery.perception.after('move_to',arm,1,result,None,trace=trace)
   loop.current=InteractionState('frozen_r15',selected['instruction'],
       {**selected['description'],'relation':'lift'},binding,target)
   loop.current.regrasp_origin=list(measured['regrasp_xyz_m']);loop.current.holder=arm if gripped.get('holding') else None
   loop.new_close_arm=None
   try:loop.after('move_to',{'arm':arm,'gripper':1},result,verification)
   except InteractionPending:pass
   # Both positive and negative fixtures stop here. Never convert unknown to success.
   break
 write(out/'frozen-result.json',{'mode':mode,'verification':verification,'commands':commands,
      'terminal_reached':loop.current.terminal_reached,'finish':kit.finish,
      'post_terminal_actions':post_terminal_actions,'scope':'fixed native command replay with frozen r15 measured target; not a fresh perception rerun'})
 if kit.finish is None:kit.finish={'status':'stuck','summary':'Frozen local replay ended without confirmed terminal success.'}
 return {'status':'completed','returncode':0}

def main():
 import argparse
 cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--mode',choices=['positive','empty','wrong'],action='append');args=cli.parse_args()
 root=args.out.resolve();root.mkdir(parents=True,exist_ok=False)
 baseline=REPO/'outputs/generic-interaction-loop-r15/source_snapshot/pyrualean'
 current=REPO/'source/src/pyrualean';allowed={'sam3_grasp.py','interaction_loop.py'}
 differences=[str(p.relative_to(baseline)) for p in baseline.rglob('*.py') if (current/p.relative_to(baseline)).read_bytes()!=p.read_bytes()]
 if set(differences)-allowed:raise RuntimeError(f'Unfrozen upstream changes: {differences}')
 shutil.copytree(current,root/'source_snapshot/pyrualean',ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copytree(REPO/'source/integrations',root/'source_snapshot/integrations',ignore=shutil.ignore_patterns('__pycache__'))
 os.environ['FROZEN_IDENTITY_SOURCE']=str(root/'source_snapshot')
 config=read(REPO/'outputs/generic-interaction-loop-r15/placement-0/config-local.json')
 write(root/'freeze-manifest.json',{'reference':str(REFERENCE),'changed_files':differences,
     'sha256':{str(p.relative_to(current)):hashlib.sha256(p.read_bytes()).hexdigest() for p in current.rglob('*.py')},
     'positive_action_end_call':198,'budget_s':240,'negative_injections':['empty contact offset +80 mm X','white instance RGB contact'],
     'frozen_inputs':'r15 executed native commands and RGB-derived target; no online replanning'})
 for mode in (args.mode or ('positive','empty','wrong')):
  write(root/f'config-{mode}.json',config)
  run('stack_blocks',46,mode,root=root,prepare=prepare,budget_s=240,entry=[str(Path(__file__).resolve()),'--policy'])
  path=root/'stack_blocks-46'/mode/'frozen-result.json'
  data=read(path) if path.exists() else {}
  print(mode,{'status':(data.get('verification') or {}).get('status'),'terminal_reached':data.get('terminal_reached'),'finish':data.get('finish')},flush=True)

if __name__=='__main__':
 if '--policy' in sys.argv:
  sys.argv.remove('--policy')
  from run_local_loop import install_local_instruction,CASES
  os.environ['PYRUA_LOCAL_INSTRUCTION']=CASES['placement'][3];install_local_instruction()
  from pyrualean import play
  play.run_openai_agent=lambda prompt,images,kit,out_dir,**kwargs:fixture(kit,Path(out_dir))
  raise SystemExit(play.main())
 main()
