"""Public progress only; never read evaluator truth from a running episode."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
def read(path):
 try:return json.loads(path.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return {}
def records(path):
 out=[]
 if path.exists():
  for line in path.read_text().splitlines():
   try:out.append(json.loads(line))
   except json.JSONDecodeError:pass
 return out
rows=[]
for pair in sorted((a.root/'outputs').glob('*')):
 state=read(pair/'status.json')
 for episode in sorted(pair.glob('*-s0/*')):
  if episode.name not in ('prior','simple'):continue
  scored=read(episode/'scored.json');admission=read(episode/'admission.json')
  tools=[e for e in records(episode/'openai_events.jsonl') if e.get('type')=='tool']
  phases=records(episode/'observation_phases/events.jsonl')
  public=[e for e in phases if e.get('type')=='interaction_loop']
  last=(public[-1].get('report') or {}) if public else {}
  rows.append(dict(case=pair.name,backend='LK' if episode.name=='prior' else 'CoTracker3',
   state=scored.get('status', 'waiting_for_gpu' if admission.get('admitted') is False else state.get('state','starting')),
   official_success=scored.get('official_success'),official_score=scored.get('official_score'),
   planner_tools=len(tools),last_tool=tools[-1].get('tool') if tools else None,
   policy_elapsed_at_last_tool=tools[-1].get('t') if tools else None,
   last_public_phase=last.get('reason'),source_loaded=(episode/'loaded-tracker.json').exists()))
print(json.dumps(dict(queue=read(a.root/'queue/status.json'),episodes=rows),ensure_ascii=False,indent=2))
