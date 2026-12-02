"""Replay image delivery selection on an actual archived auxiliary request."""
import argparse,hashlib,json
from collections import OrderedDict
from pathlib import Path
from pyrualean.camera_evidence import select_camera_images
p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('--request',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
archive=a.episode/'harness_model_calls.jsonl'
x=next(json.loads(l) for l in archive.read_text().splitlines() if json.loads(l)['request']==a.request)
c=x['messages'][-1]['content'];text=c if isinstance(c,str) else next(v['text'] for v in c if v.get('type')=='text')
data=json.JSONDecoder().raw_decode(text)[0]
evidence=OrderedDict((e['id'],e) for e in data['available_evidence']);pixels={}
for ref,e in evidence.items():
 if e['type']!='image':continue
 f=a.episode/'general_harness/evidence'/f'{ref}.png'
 if not f.exists():continue
 pixels[ref]=f.read_bytes()
 assert hashlib.sha256(pixels[ref]).hexdigest()==e['sha256'],ref
pending=[e['id'] for e in data['new_evidence']]
original=[r for r in pending if r in pixels][-data['limits']['max_images']:]
assert set(original)==set(data['evidence_delivery']['attached_image_ids'])
selected=select_camera_images(evidence,pixels,pending,data['motion_epoch'],data['limits']['max_images'])
result=dict(scope='Exact archived request image-selection replay; no model call or physical-truth inference.',request=a.request,role=x['role'],motion_epoch=data['motion_epoch'],max_images=data['limits']['max_images'],archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),original_attached=original,
 retained_attached=[dict(id=r,camera=evidence[r].get('openvl_source',{}).get('camera'),motion_epoch=evidence[r]['motion_epoch'],current_eligible=evidence[r]['current_eligible'],sha256=hashlib.sha256(b).hexdigest()) for r,b in selected])
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
