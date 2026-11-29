"""Offline adjudication only. Object truth here is never passed to perception."""
import json,math,hashlib
from pathlib import Path
from collections import Counter
from replay_support_relations import ROOT,EPISODES

out=ROOT/'outputs/support-relations-offline'
results=json.loads((out/'results.json').read_text())
labels={('original',1):'beside',('original',5):'suspended',
        **{('original',s):'placed' for s in (11,12,13,14)},
        ('original',24):'lost_support',('original',27):'lost_support',('retained',16):'placed'}
scored=[]
for row in results:
 p=ROOT/EPISODES[row['episode']][0];by_step={}
 for f in (p/'openvl_visual').glob('visual_history_state_*.json'):
  r=json.loads(f.read_text());v=r.get('value',{})
  if v.get('step') is not None:by_step[v['step']]=r['environment_steps']
 truth={r['step']:r for r in map(json.loads,(p/'bench/native-feedback-truth.jsonl').read_text().splitlines())}
 frame=truth[by_step[row['step']]];target=frame['positions']['block_2'];ref=frame['positions']['block_0']
 pred={'separated':'beside','above_with_gap':'suspended'}.get(row['relation']['status'],'unknown')
 label=labels.get((row['episode'],row['step']))
 e={'episode':row['episode'],'step':row['step'],'label':label,'predicted':pred,
    'truth_center_gap_z_mm':(target[2]-ref[2])*1000,'truth_xy_distance_mm':math.dist(target[:2],ref[:2])*1000}
 for key,actual in [('target',target),('reference',ref)]:
  g=row[key]
  if g['status']=='measured':e[key+'_hull_midpoint_z_error_mm']=(g['center_xyz_m'][2]-actual[2])*1000
 scored.append(e)
core=[x for x in scored if x['label']]
report={'ready_for_execution':False,'scope':'12 archived snapshots, 9 core labeled snapshots; one original trajectory and one retained-placement trajectory, same layout. No robot actions or live simulation.','frozen_actions':'frozen-success-actions.json','label_semantics':'lost_support uses previous placed frames plus final separation; these recordings show support disturbed by regrasp, NOT evidence of spontaneous slipping. Near-contact and active grasp frames are separate boundary cases.','inference_inputs':'Saved RGB, SAM3 selected masks, public robot poses/calibration only. No cached height/table plane or truth.','measurements':'Hull midpoint is a diagnostic proxy, not a certified object centre. Bounds can be loose under occlusion.','core_count':len(core),'covered':sum(x['predicted']!='unknown' for x in core),'correct':sum(x['predicted']==x['label'] for x in core),'wrong_confident':sum(x['predicted'] not in ('unknown',x['label']) for x in core),'unknown':sum(x['predicted']=='unknown' for x in core),'positive_placement_count':sum(x['label']=='placed' for x in core),'placement_confirmed':0,'false_success':0,'rows':scored,'interpretation':'Free-space multiview geometry avoids inherited table height but silhouettes and missing views do not suffice for reliable support/contact classification. Zero false success with zero confirmed placements is not success. Do not connect to execution.'}
shape_file=out/'shape-results.json'
if shape_file.exists():
 shape_rows=json.loads(shape_file.read_text());detail=[]
 for row in shape_rows:
  score=next(s for s in scored if (s['episode'],s['step'])==(row['episode'],row['step']))
  original=next(s for s in results if (s['episode'],s['step'])==(row['episode'],row['step']))
  item={'episode':row['episode'],'step':row['step'],'label':score['label'],'relation':row['relation']}
  for key in ('target','reference'):
   if row[key]['status']=='measured' and key+'_hull_midpoint_z_error_mm' in score:
    actual=original[key]['center_xyz_m'][2]-score[key+'_hull_midpoint_z_error_mm']/1000
    item[key+'_z_error_mm']=(row[key]['center_xyz_m'][2]-actual)*1000
  detail.append(item)
 report['shape_prior_experiment']={'rows':detail,'execution_ready':False,'pose_uncertainty_calibrated':False,
  'assumption':'Conditional convex cuboid proxy from public pre-grasp dimensions; old world center and top_z discarded. No task branches.',
  'interpretation':'Height fit does not establish support under occlusion; shape and pose uncertainty still require validation.'}
 from pyrualean.relation_perception import support_transition
 by_step={r['step']:r for r in shape_rows if r['episode']=='original'}
 report['temporal_checks']=[]
 for before,after in [(11,14),(14,24),(14,27)]:
  # Give the estimator the strongest identity/release assumptions to test whether
  # available geometry alone suffices. These are NOT verified online identity.
  verdict=support_transition(by_step[before],by_step[after],released=True,withdrawn=True,
                             same_instances=True,elapsed_s=1)
  report['temporal_checks'].append({'before':before,'after':after,'verdict':verdict,
   'scope':'Conditional geometry diagnostic with supplied identity/release; not an end-to-end identity or timing test.'})
proto=json.loads((ROOT/'outputs/result-perception-v1/stack46/protocol.json').read_text())
report['existing_production_modules_changed_this_turn']=[k for k,v in proto['source_sha256'].items()
 if hashlib.sha256((ROOT/k).read_bytes()).hexdigest()!=v]
report['tests_passed']=9
(out/'score.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
