"""Export a completed static-assumption clip: RGB, query pixels and robot joints only.

Intermediate joints come from the evaluator recorder's robot encoder channel;
only step/joints are whitelisted, and public endpoint states must agree. Object
poses, meshes, depth, reward and task labels are excluded from the frozen input.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pyrualean.hosts import robodojo_sight as sight, robodojo_kinematics as kin


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--before',type=int,required=True)
    p.add_argument('--after',type=int,required=True)
    p.add_argument('--camera',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); assert (a.episode/'result.json').exists()
    events=rows(a.episode/'general_harness/events.jsonl')
    event=next(e for e in events if e.get('event')=='continuous_perception'
               and e.get('camera')==a.camera and e.get('before_step')==a.before and e.get('after_step')==a.after)
    assert event['static_assumption'] and event['reference_step']==a.before
    encoder={r['step']:r['joints'] for r in rows(a.episode/'bench/native-feedback-truth.jsonl')}
    public={}
    for path in (a.episode/'openvl_visual').glob('visual_history_state*.json'):
        d=json.loads(path.read_text())
        if d.get('relation')=='returned_action_observation': public[d['environment_steps']]=d['value']
    for step in (a.before,a.after):
        assert all(np.allclose(public[step][arm]['joints'],encoder[step][arm],atol=1e-6) for arm in kin.ARMS)
    video_path=next((a.episode/'bench/eval_result').rglob('*'+a.camera+'*.mp4'))
    cap=cv2.VideoCapture(str(video_path));cap.set(cv2.CAP_PROP_POS_FRAMES,a.before)
    images=[];poses=[]
    arm='left' if a.camera=='cam_left_wrist' else 'right'
    for step in range(a.before,a.after+1):
        ok,im=cap.read(); assert ok
        images.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        flange=kin.fk(arm,encoder[step][arm])
        view=sight.head_view() if a.camera=='cam_head' else sight.wrist_view([*flange[:3,3],*kin.quat_wxyz(flange[:3,:3])])
        poses.append(view.pose)
    cap.release()
    checks=[]
    for offset,step in [(0,a.before),(-1,a.after)]:
        png=np.array(Image.open(a.episode/'steps'/f"{public[step]['step']:04d}"/(a.camera+'.png')).convert('RGB'))
        checks.append(float(np.mean(np.abs(images[offset].astype(float)-png))))
        assert checks[-1]<5
    a.out.mkdir(parents=True,exist_ok=False)
    packet=a.out/'sensors.npz'
    np.savez_compressed(packet,video=np.stack(images),poses=np.stack(poses),
        queries_rc=np.asarray(event['reference_pixels_rc']),
        intrinsic=np.array([[view.fx,0,view.cx],[0,view.fy,view.cy],[0,0,1.]]))
    (a.out/'manifest.json').write_text(json.dumps(dict(scope=__doc__,episode=str(a.episode),
        camera=a.camera,native_steps=list(range(a.before,a.after+1)),packet=packet.name,
        sha256=hashlib.sha256(packet.read_bytes()).hexdigest(),
        endpoint_rgb_mean_error=checks,query_source='Logged original runtime queries, no future point selection'),indent=2)+'\n')
    print('Frozen',len(images),'frames',len(event['reference_pixels_rc']),'queries',flush=True)


if __name__=='__main__':main()
