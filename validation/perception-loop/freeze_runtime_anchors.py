"""Freeze causal runtime anchors and subsequent RGB; never read simulator truth."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--max-frames', type=int, default=16)
    parser.add_argument('--end-step', type=int, help='Public sensor checkpoint ending this replay')
    args = parser.parse_args()
    if not (args.episode/'result.json').exists():
        raise ValueError('Only finished RGB recordings may be frozen')
    states = {}
    for path in (args.episode/'openvl_visual').glob('visual_history_state*.json'):
        entry=json.loads(path.read_text())
        if entry.get('relation')=='returned_action_observation':
            states[entry['environment_steps']]=entry['value']
    args.out.mkdir(parents=True,exist_ok=False)
    clips=[]
    for line in (args.episode/'observation_phases/events.jsonl').read_text().splitlines():
        event=json.loads(line)
        if event.get('type')!='paired_measurement':continue
        packet=event['packet'];step=packet['step'];state=states.get(step)
        if state is None:continue
        for arm in ('left','right'):
            if state[arm]['gripper']<.9:continue
            camera=f'cam_{arm}_wrist'
            fits=[];seen=set()
            for fit in packet.get('source',{}).get('constraints',[]):
                if fit.get('status')!='ok' or fit.get('cameras',[None])[0]!=camera:continue
                if not all(k in fit for k in ('source_rc','xyz_m')):continue
                key=tuple(fit['source_rc'])
                if key not in seen:fits.append(fit);seen.add(key)
            if len(fits)<4:continue
            video_path=next((args.episode/'bench/eval_result').rglob('*'+camera+'*.mp4'))
            cap=cv2.VideoCapture(str(video_path));end=min(step+args.max_frames-1,max(states),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1)
            if args.end_step is not None:
                if args.end_step not in states:
                    raise ValueError('The selected endpoint must have a public sensor reading')
                end=min(end,args.end_step)
            if end<=step:cap.release();continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,step);images=[]
            for index in range(step,end+1):
                ok,image=cap.read()
                if not ok:raise ValueError('Incomplete video')
                images.append(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            cap.release();video=np.stack(images)
            png=np.array(Image.open(args.episode/'steps'/f"{state['step']:04d}"/(camera+'.png')).convert('RGB'))
            difference=float(np.mean(np.abs(video[0].astype(float)-png)))
            if difference>5:raise ValueError('Native video frame and public RGB differ')
            key=f'{camera}-{step}';path=args.out/(key+'.npz')
            np.savez_compressed(path,video=video)
            clips.append(dict(id=key,camera=camera,native_steps=list(range(step,end+1)),
                packet=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),episode=str(args.episode),
                queries_rc=[f['source_rc'] for f in fits],anchor_xyz_m=[f['xyz_m'] for f in fits],
                anchor_source_methods=sorted({f['method'] for f in fits}),
                first_png_video_mean_absolute_difference=difference,
                seed_source='Accepted runtime geometry at this open-hand frame, no future RGB or truth'))
    (args.out/'manifest.json').write_text(json.dumps(dict(clips=clips),indent=2))
    print([(c['id'],len(c['queries_rc']),len(c['native_steps'])) for c in clips])


if __name__=='__main__':
    main()
