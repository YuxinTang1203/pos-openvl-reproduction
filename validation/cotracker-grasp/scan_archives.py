"""Inventory recorded one-grasp probes without starting simulator or model."""
import argparse,json
from pathlib import Path
import cv2
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
rows=[]
for group in ('grasp-probes-r2','completion-evidence-300','completion-joint-300','grasp-budget-600'):
 for f in sorted((a.root/group).glob('*/*/simple/scored.json')):
  r=json.loads(f.read_text()); ep=f.parent
  videos=list((ep/'bench/eval_result').rglob('*cam_head_*.mp4'))
  if len(videos)!=1:continue
  c=cv2.VideoCapture(str(videos[0])); n=int(c.get(cv2.CAP_PROP_FRAME_COUNT));c.release()
  lifts=r.get('identity_scoring',{}).get('explicit_lifts',[])
  calls=[json.loads(x) for x in (ep/'calls.jsonl').read_text().splitlines()]
  masks=[x for x in calls if x['tool']=='locate_mask' and x['kwargs'].get('camera')=='cam_head' and x['summary'].get('top_z')]
  rows.append(dict(episode=str(ep),video=str(videos[0]),frames=n,selected=r.get('selected_offline'),lifts=lifts,
    head_masks=len(masks),images=[x.name for x in (ep/'images').glob('*cam_head*')]))
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(rows,indent=2))
print(json.dumps([dict(case=Path(x['episode']).parts[-3],group=Path(x['episode']).parts[-4],frames=x['frames'],masks=x['head_masks'],lifts=x['lifts']) for x in rows],indent=2))
