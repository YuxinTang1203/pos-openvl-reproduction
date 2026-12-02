"""Offline fixed-image SAM3 query probe; never called by the policy."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from pyrualean.hosts.sam3_local import LocalSam3


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--episode',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--plan',type=Path)
    args=parser.parse_args()
    # Predeclared prompts, same images/checkpoint/threshold. No simulator labels.
    prompts=[
        'the white test tube with orange cap on the right side of the table',
        'white test tube with orange cap',
        'test tube',
    ]
    names=['014_cam_head.before_close_110.png','015_cam_right_wrist.before_close_110.png']
    if args.plan:
        plan=json.loads(args.plan.read_text())
        prompts,names=plan['prompts'],plan['images']
    else:plan=dict(prompts=prompts,images=names)
    args.out.mkdir(parents=True,exist_ok=True)
    model=LocalSam3()
    rows=[]
    for name in names:
        image=args.episode/'images'/name
        pixels=np.asarray(Image.open(image).convert('RGB'))
        for index,prompt in enumerate(prompts):
            start=time.monotonic()
            candidates=model.segment_all(pixels,text_prompt=prompt,min_score=.2)
            masks=[]
            for candidate_index,candidate in enumerate(candidates):
                mask_name=f'{image.stem}-q{index}-c{candidate_index}.png'
                Image.fromarray(candidate.mask.astype(np.uint8)*255).save(args.out/mask_name)
                masks.append(dict(score=candidate.score,box=candidate.box,
                    area=int(candidate.mask.sum()),mask=mask_name))
            rows.append(dict(image=str(image),image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                prompt=prompt,min_score=.2,wall_s=time.monotonic()-start,candidates=masks))
    result=dict(scope='exploratory fixed-image query sensitivity; not object identity accuracy or online task improvement',
        checkpoint=os.environ.get('SAM3_CHECKPOINT_PATH'),plan=plan,rows=rows)
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
