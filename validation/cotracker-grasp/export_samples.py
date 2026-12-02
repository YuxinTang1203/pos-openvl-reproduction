"""Recover calibrated RGB short lifts from evaluator videos and public call records.

Object truth is written to labels.json only; inference packets contain RGB,
SAM masks, estimated top height, calibration and measured robot joints.
"""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as rle
from pyrualean.hosts import robodojo_sight as sight


def records(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def export(row, out):
    ep = Path(row['episode'])
    truth_rows = records(ep/'bench/native-feedback-truth.jsonl')
    truth = {x['step']: x for x in truth_rows}
    cap = cv2.VideoCapture(row['video']); frames=[]
    while True:
        ok, bgr = cap.read()
        if not ok: break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != max(truth)+2 or set(truth) != set(range(max(truth)+1)):
        raise ValueError('Video/native-step continuity mismatch')
    calls = records(ep/'calls.jsonl'); cursor=0; closes=[]
    for c in calls:
        start=cursor; cursor+=c.get('env_steps') or 0
        if c['tool']=='grip' and c['kwargs'].get('gripper')==1 and cursor>start:
            closes.append((start,cursor,c['kwargs']['arm']))
    pngs=list((ep/'openvl_visual').glob('frame_*.png'))+list((ep/'images').glob('*.png'))
    hashes={}
    for p in pngs:
        rgb=np.asarray(Image.open(p).convert('RGB'))
        hashes[hashlib.sha256(rgb.tobytes()).hexdigest()]=(p,rgb)
    outputs=[]
    for i,lift in enumerate(row['lifts']):
        before,end,arm=lift['before_native_step'],lift['after_native_step'],lift['arm']
        closing=[x for x in closes if x[2]==arm and before<=x[0]<end]
        if not closing: raise ValueError('No matching explicit close')
        closure=closing[0][1]
        candidates=[c for c in calls if c['tool']=='locate_mask' and c['kwargs'].get('camera')=='cam_head'
                    and c['summary'].get('top_z') and c['kwargs'].get('source_step',end+1)<=before]
        if not candidates: raise ValueError('No frozen head mask')
        c=max(candidates,key=lambda x:x['kwargs']['source_step'])
        start=c['kwargs']['source_step']; source_hash=c['kwargs']['source_rgb_sha256']
        source_path,source_rgb=hashes[source_hash]
        source_mse=float(np.mean((frames[start].astype(float)-source_rgb.astype(float))**2))
        if source_mse>50: raise ValueError(f'PNG/video source mismatch {source_mse}')
        mask=rle.decode(c['kwargs']['mask_rle']).astype(bool)
        name=f'{ep.parts[-4]}-{ep.parts[-3]}-{i}'
        packet=out/f'{name}.npz'
        view=sight.head_view()
        np.savez_compressed(packet, rgb=np.stack(frames[start:end+1]),mask=mask,
            joints=np.array([truth[s]['joints'][arm] for s in range(start,end+1)]),
            K=np.array([[view.fx,0,view.cx],[0,view.fy,view.cy],[0,0,1]]),camera_pose=view.pose,
            top_z=c['summary']['top_z'],motion_start=closure-start,arm=arm)
        outputs.append(dict(id=name,packet=packet.name,frames=end-start+1,arm=arm,
            source_step=start,closure_step=closure,end_step=end,source_png=str(source_path),
            source_png_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
            source_rgb_sha256=source_hash,source_video=str(row['video']),source_mse=source_mse,
            packet_sha256=hashlib.sha256(packet.read_bytes()).hexdigest(),
            label=lift['truth'],label_basis='archived_evaluator_selected_instance_rigid_motion',
            label_details=lift,selected_offline=row['selected']))
    return outputs


def main():
    p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);samples=[];excluded=[]
    for row in json.loads(a.inventory.read_text()):
        if not row['lifts']:excluded.append(dict(episode=row['episode'],reason='no_explicit_lift'));continue
        try:samples.extend(export(row,a.out))
        except (ValueError,KeyError,FileNotFoundError) as e:excluded.append(dict(episode=row['episode'],reason=str(e)))
    report=dict(samples=samples,excluded=excluded,scope='Recovered real simulation recordings; no new simulation yet. Video index equals native step, plus terminal duplicate. Audited against per-step client code and source PNGs.')
    (a.out/'labels.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(samples=[{k:x[k] for k in ('id','frames','label','source_mse')} for x in samples],excluded=excluded),indent=2))
if __name__=='__main__':main()
