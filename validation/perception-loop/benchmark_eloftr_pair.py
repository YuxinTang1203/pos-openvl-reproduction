"""Offline official EfficientLoFTR candidate on a saved failed RGB pair.

Native semi-dense query locations differ from RoMa. Compare independently
scored point error/coverage, not a shared-query recall or model confidence.
No truth, asset geometry or target labels enter inference.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForKeypointMatching

from pyrualean.hosts import robodojo_sight as sight
from pyrualean.phase_geometry import triangulate_point
from pyrualean.roma_correspondence import region, alignment_turns, rotate_pixels
from pyrualean.visible_correspondence import contains


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--segmentation', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(3)
    record = json.loads((a.segmentation/'report.json').read_text())
    episode, step = Path(record['episode']), record['step']
    assert (episode/'result.json').exists()
    public = next(d['value'] for path in (episode/'openvl_visual').glob('visual_history_state*.json')
                  if (d:=json.loads(path.read_text())).get('relation')=='returned_action_observation'
                  and d['environment_steps']==step)
    names = ['cam_head','cam_left_wrist']
    views = [sight.head_view(), sight.wrist_view(public['left']['eef_pos']+public['left']['eef_quat'])]
    images = [np.array(Image.open(episode/'steps'/f"{public['step']:04d}"/(name+'.png')).convert('RGB')) for name in names]
    masks = [np.load(a.segmentation/(name+'-point.npy')) for name in names]
    processor = AutoImageProcessor.from_pretrained(a.assets,local_files_only=True)
    model = AutoModelForKeypointMatching.from_pretrained(a.assets,local_files_only=True).eval().to('cuda')
    output = dict(scope=__doc__,episode=str(episode),step=step,
                  provenance=json.loads((a.assets/'provenance.json').read_text()),results={})
    for mode in ('full','aligned_context_crop'):
        turns = alignment_turns(*views) if mode!='full' else 0
        crops, offsets = zip(*(region(im,m,mode!='full') for im,m in zip(images,masks)))
        crops = [crops[0],np.ascontiguousarray(np.rot90(crops[1],turns))]
        inputs = processor([Image.fromarray(im) for im in crops],return_tensors='pt').to('cuda')
        started = time.monotonic()
        with torch.inference_mode():
            prediction = model(**inputs)
        results = processor.post_process_keypoint_matching(prediction,[[im.shape[:2] for im in crops]],threshold=.2)[0]
        source = results['keypoints0'].cpu().numpy()[:,::-1]+offsets[0]
        target = rotate_pixels(results['keypoints1'].cpu().numpy()[:,::-1],crops[1].shape[:2],-turns)+offsets[1]
        confidence = results['matching_scores'].cpu().numpy()
        inner = [cv2.erode(np.uint8(m),np.ones((3,3),np.uint8)).astype(bool) for m in masks]
        keep = contains(inner[0],source)&contains(inner[1],target)
        fits = []
        for src,dst,score in zip(source[keep],target[keep],confidence[keep]):
            fit = triangulate_point(views,[src,dst],pixel_sigma_px=2.,min_ray_angle_deg=5.,max_reprojection_px=4.,max_std_m=.020)
            fit.update(source_rc=src.tolist(),target_rc=dst.tolist(),cameras=names,
                       confidence=float(score),method='official_efficientloftr',geometry_kind='point')
            fits.append(fit)
        torch.cuda.synchronize()
        output['results'][mode] = dict(seconds=time.monotonic()-started,
            native_matches=len(source),mask_supported_queries=int(keep.sum()),
            packet=dict(step=step,source=dict(constraints=fits)))
        print(mode,'native',len(source),'mask_supported',int(keep.sum()),'geometry',sum(f['status']=='ok' for f in fits),flush=True)
    a.out.write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    main()
