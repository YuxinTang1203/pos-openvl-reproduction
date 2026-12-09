"""Freeze SAM masks and GPU DINO features for an isolated matcher comparison.

The clicks below are image annotations of visible instances in a finished run,
not simulator labels or runtime policy inputs. Both matchers consume the same
mask and features. This evaluates matching conditional on instance selection.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.dinov2_features import Dinov2Features


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not (a.episode / 'result.json').exists():
        raise ValueError('Only completed episodes can enter this offline benchmark')
    a.out.mkdir(parents=True, exist_ok=True)
    annotations = [(92, 'purple', [140, 320], [213, 227]),
                   (116, 'purple', [130, 235], [213, 226]),
                   (116, 'wood', [150, 330], [228, 219])]
    states = {}
    for f in (a.episode/'openvl_visual').glob('visual_history_state*.json'):
        e = json.loads(f.read_text())
        if e.get('relation') == 'returned_action_observation':
            states[e['environment_steps']] = e['value']
    sam = LocalSam3()
    cases = []
    for step, label, left_click, head_click in annotations:
        state = states[step]
        folder = a.episode/'steps'/f"{state['step']:04d}"
        images = [np.asarray(Image.open(folder/(c+'.png')))[..., :3]
                  for c in ('cam_left_wrist', 'cam_head')]
        masks = [sam.segment(im, point=rc).mask.astype(bool)
                 for im, rc in zip(images, (left_click, head_click))]
        hand = state['left']
        views = [sight.wrist_view(hand['eef_pos']+hand['eef_quat']), sight.head_view()]
        name = f'{step}-{label}'
        cameras = [dict(shape=v.shape, intrinsic_matrix=[[v.fx, 0, v.cx], [0, v.fy, v.cy], [0, 0, 1]],
                        extrinsic_matrix=v.pose.tolist()) for v in views]
        cases.append(dict(id=name, cameras=cameras, native_step=step, annotation_rc=[left_click, head_click]))
        np.savez_compressed(a.out/(name+'.npz'), rgb_a=images[0], rgb_b=images[1], mask_a=masks[0], mask_b=masks[1])
        print('segmented', name, [int(m.sum()) for m in masks], flush=True)
    del sam
    gc.collect()
    torch.cuda.empty_cache()
    features = Dinov2Features(a.assets, device='cuda')
    for case in cases:
        path = a.out/(case['id']+'.npz')
        with np.load(path) as f:
            data = dict(f)
        for name in ('a', 'b'):
            rc, tokens = features.region_features(data['rgb_'+name], data['mask_'+name])
            data['rc_'+name] = rc
            data['features_'+name] = tokens.float().cpu().numpy()
        np.savez_compressed(path, **data)
        case['packet'] = path.name
        case['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        print('encoded', case['id'], flush=True)
    # A diagnostic pair with common visible material at comparable resolution.
    # It is scored separately; it is not substituted for the difficult head/wrist pairs.
    first, second = cases[0], cases[1]
    data = {}
    for suffix, case in zip(('a', 'b'), (first, second)):
        with np.load(a.out/case['packet']) as packet:
            for field in ('rgb', 'mask', 'rc', 'features'):
                data[field+'_'+suffix] = packet[field+'_a']
    path = a.out/'92-116-purple.npz'
    np.savez_compressed(path, **data)
    cases.append(dict(id='92-116-purple', packet=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        cameras=[first['cameras'][0], second['cameras'][0]], native_step=92,
        annotation_rc=[first['annotation_rc'][0], second['annotation_rc'][0]],
        reference_cases=[first['id'], second['id']],
        scope='two wrist observations; static-object assumption must be checked by offline evaluator'))
    (a.out/'manifest.json').write_text(json.dumps(dict(cases=cases,
        scope='isolated matching; frozen SAM3 click-selected masks, GPU DINOv2 features; no policy truth inputs'), indent=2))


if __name__ == '__main__':
    torch.set_num_threads(3)
    main()
