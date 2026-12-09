"""Measure recorded visible material with real SAM3/DINOv2, without an LLM.

The manifest supplies image clicks and camera calibration from completed runs.
Clicks condition this test on instance selection; they do not test tracking or
task understanding. No simulator object pose enters inference.
"""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from pyrualean.dinov2_features import Dinov2Features
from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.visible_correspondence import VisibleMatcher, measure_visible_feature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.frozen / 'manifest.json').read_text())
    report = dict(api_calls=0, device='cuda', cases=[], limitations=[
        'Instance identity is supplied by annotated image clicks, not evaluated.',
        'Temporal pairs assume the recorded object was stationary.',
        'Accepted geometry is not a calibrated accuracy or grasp-success metric.',
        'SAM3 and DINOv2 run again on the GPU; frozen descriptors are not reused.'])
    pending = []
    sam = LocalSam3()
    for case in manifest['cases']:
        path = args.frozen / case['packet']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        with np.load(path) as packet:
            images = [packet['rgb_' + name] for name in ('a', 'b')]
        started = time.monotonic()
        masks = [sam.segment(image, point=point) for image, point in zip(images, case['annotation_rc'])]
        row = dict(id=case['id'], packet_sha256=case['sha256'],
                   segmentation_s=time.monotonic() - started,
                   mask_pixels=[int(m.mask.sum()) if m.found else 0 for m in masks])
        report['cases'].append(row)
        if not all(m.found for m in masks):
            row.update(status='unknown', reason='instance_mask_unavailable')
            continue
        pending.append((case, images, [m.mask for m in masks], row))
    del sam
    gc.collect()
    torch.cuda.empty_cache()
    features = Dinov2Features(args.assets, device='cuda')
    for case, images, masks, row in pending:
        views = [calibrated_view(camera) for camera in case['cameras']]
        frames = {name: dict(view=view, rgb=image, mask=mask)
                  for name, view, image, mask in zip(('a', 'b'), views, images, masks)}
        started = time.monotonic()
        measured = measure_visible_feature(VisibleMatcher(features), {'kind': 'point'}, [], frames)
        attempts = measured['matching_diagnostics']
        row.update(geometry_s=time.monotonic() - started,
                   attempted_points=len(attempts), accepted_points=sum(x['status'] == 'ok' for x in attempts),
                   rejection_reasons=dict(Counter(x['reason'] for x in attempts if x['status'] != 'ok')),
                   visible_surface=measured.get('visible_surface'),
                   functional_part_status=measured['status'])
        print(json.dumps({k: v for k, v in row.items() if k != 'visible_surface'}), flush=True)
    report['source_hashes'] = {name: hashlib.sha256((Path('source/src/pyrualean') / name).read_bytes()).hexdigest()
                              for name in ('interaction_observation.py', 'interaction_loop.py',
                                           'visible_correspondence.py', 'dinov2_features.py')}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
