"""Compact public progress; evaluator truth is inspected only after policy exit."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
def records(path):
 if not path.exists():return []
 out=[]
 for line in path.read_text().splitlines():
  try:out.append(json.loads(line))
  except json.JSONDecodeError:pass
 return out
rows=[]
for episode in sorted(a.root.glob('*-s*/*')):
 if not episode.is_dir() or episode.name not in ('prior','simple'):continue
 calls=records(episode/'calls.jsonl');events=records(episode/'observation_phases/events.jsonl')
 result=json.loads((episode/'result.json').read_text()) if (episode/'result.json').exists() else {}
 admission=json.loads((episode/'admission.json').read_text()) if (episode/'admission.json').exists() else {}
 pending_status='waiting_for_gpu' if admission.get('admitted') is False else 'running'
 fixture=json.loads((episode/'fixture-setup.json').read_text()) if (episode/'fixture-setup.json').exists() else {}
 oe=records(episode/'openai_events.jsonl');tool_events=[e for e in oe if e.get('type')=='tool']
 perception=[]
 for e in events:
  if e.get('type')!='interaction_perception':continue
  m=e.get('selected_motion') or {}
  perception.append(dict(status=e.get('status'),tracker=m.get('tracker'),camera=m.get('camera'),
   tracking_status=m.get('status'),reason=m.get('reason'),points=m.get('surviving_points'),
   view_selection=m.get('view_selection')))
 rows.append(dict(case=episode.parent.name,mode=episode.name,status=result.get('status',pending_status),
  native_steps=sum(x.get('env_steps') or 0 for x in calls)+fixture.get('native_steps',0) if calls else None,calls=len(calls),
  planner_tools=len(tool_events),last_planner_tool=tool_events[-1] if tool_events else None,
  last_tools=[dict(tool=c['tool'],ok=c.get('ok'),error=c.get('error')) for c in calls[-4:]],
  model_calls=len(records(episode/'harness_model_calls.jsonl')),perception=perception,
  reported_finish=result.get('finish')))
print(json.dumps(rows,ensure_ascii=False,indent=2))
