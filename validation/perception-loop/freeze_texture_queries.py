"""Replace uniform queries with standard Shi-Tomasi corners on the same SAM mask.

Replays SAM on the original PNG and requires its cleaned mask to reproduce every
logged uniform query exactly. No guessed region or evaluator object mask is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image
from pyrualean import sam3_grasp
from pyrualean.hosts.sam3_local import LocalSam3
from replay_continuous_observation import image_state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();manifest=json.loads((a.input/'manifest.json').read_text())
    episode=Path(manifest['episode']);step=manifest['native_steps'][0];camera=manifest['camera']
    with np.load(a.input/manifest['packet']) as d:data={k:d[k] for k in d.files}
    public=next(d['value'] for f in (episode/'openvl_visual').glob('visual_history_state*.json')
                if (d:=json.loads(f.read_text())).get('relation')=='returned_action_observation' and d['environment_steps']==step)
    prepared=next(e['report'] for line in (episode/'observation_phases/events.jsonl').read_text().splitlines()
                  if (e:=json.loads(line)).get('type')=='interaction_loop' and e.get('report',{}).get('reason')=='prepared')
    rgb=np.array(Image.open(episode/'steps'/f"{public['step']:04d}"/(camera+'.png')).convert('RGB'))
    primitives=NS(sam3_client=LocalSam3())
    obs=dict(image_state=image_state(public),vision={camera:dict(color=rgb)})
    view,masks,robot=sam3_grasp.observe(primitives,obs,camera,prepared['target']['query'])
    reproduced=[]
    for mask in masks:
        inner=cv2.erode(np.uint8(mask & ~robot),np.ones((3,3),np.uint8))
        pixels=np.argwhere(inner)
        if len(pixels):
            uniform=pixels[np.linspace(0,len(pixels)-1,min(64,len(pixels))).astype(int)]
            if uniform.shape==data['queries_rc'].shape and np.array_equal(uniform,data['queries_rc']):reproduced.append(inner)
    assert len(reproduced)==1, f'Expected exact logged-query mask reproduction, got {len(reproduced)}'
    inner=reproduced[0]
    corners=cv2.goodFeaturesToTrack(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),maxCorners=64,
                                   qualityLevel=.01,minDistance=4,mask=inner,blockSize=3)
    assert corners is not None, 'No textured queries; keep this as zero geometry rather than invent corners'
    data['queries_rc']=corners[:,0,::-1]
    a.out.mkdir(parents=True,exist_ok=False);packet=a.out/'sensors.npz'
    np.savez_compressed(packet,**data)
    updated={**manifest,'packet':packet.name,'sha256':hashlib.sha256(packet.read_bytes()).hexdigest(),
        'query_source':__doc__,'query_parameters':dict(maxCorners=64,qualityLevel=.01,minDistance=4,blockSize=3),
        'original_input_sha256':manifest['sha256'],'sam_query':prepared['target']['query'],
        'selected_mask_sha256':hashlib.sha256(inner.tobytes()).hexdigest(),'query_count':len(corners)}
    (a.out/'manifest.json').write_text(json.dumps(updated,indent=2)+'\n')
    print('Exact SAM mask reproduced; Shi-Tomasi queries:',len(corners),flush=True)


if __name__=='__main__':main()
