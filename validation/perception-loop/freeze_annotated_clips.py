"""Freeze RGB clips and a clicked SAM instance from completed episodes, no truth."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from PIL import Image
from pyrualean.hosts.sam3_local import LocalSam3

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'transfer-study'))
from common import sha256, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--annotations',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    annotations=json.loads(a.annotations.read_text())
    model=LocalSam3()
    result=dict(annotation_sha256=sha256(a.annotations),clips=[],
        caveats=['RGB click selects the first-frame instance; no poses, mesh or depth enter inference.',
                 'Compressed video frame index checked against recorded public sensor PNG.'])
    for entry in annotations['clips']:
        ep=Path(entry['episode'])
        if not (ep/'result.json').exists():
            raise ValueError('Only completed episodes allowed')
        state=next(r['value'] for f in (ep/'openvl_visual').glob('visual_history_state*.json')
            if (r:=json.loads(f.read_text())).get('relation')=='returned_action_observation'
            and r['environment_steps']==entry['start'])
        camera=entry['camera']
        rgb=np.asarray(Image.open(ep/'steps'/f"{state['step']:04d}"/(camera+'.png')).convert('RGB'))
        selected=model.segment(rgb,point=entry['click_rc'])
        mask=selected.mask.astype(bool) if selected.found else np.zeros(rgb.shape[:2],bool)
        video_file=next((ep/'bench/eval_result').rglob('*'+camera+'*.mp4'))
        cap=cv2.VideoCapture(str(video_file)); cap.set(cv2.CAP_PROP_POS_FRAMES,entry['start'])
        frames=[]
        for step in range(entry['start'],entry['end']+1):
            ok,image=cap.read()
            if not ok: raise ValueError('Incomplete video clip')
            frames.append(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        cap.release()
        error=float(np.mean(np.abs(frames[0].astype(float)-rgb)))
        if error>5: raise ValueError('Video and PNG not aligned')
        path=a.out/(entry['id']+'.npz')
        np.savez_compressed(path,video=np.stack(frames),mask=mask)
        result['clips'].append(dict(id=entry['id'],packet=path.name,sha256=sha256(path),
            camera=camera,episode=str(ep),native_steps=list(range(entry['start'],entry['end']+1)),
            first_png_video_mean_absolute_difference=error,video_sha256=sha256(video_file)))
        write_json(a.out/'manifest.json',result)
        print(entry['id'],int(mask.sum()),flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    main()
