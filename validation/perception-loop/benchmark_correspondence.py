"""Frozen sensor-only inference; scoring reads labels in a separate program."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pyrualean.dinov2_features import Dinov2Features
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.visible_correspondence import VisibleMatcher
from pyrualean.roma_correspondence import RoMaMatcher
from pyrualean.phase_geometry import triangulate_point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'transfer-study'))
from common import seeds, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model', choices=['baseline', 'roma_full', 'roma_crop','roma_aligned'], required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sampling', choices=['uniform', 'confident'], default='uniform')
    parser.add_argument('--align-roll', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    manifest = json.loads((args.input/'manifest.json').read_text())
    matcher = (VisibleMatcher(Dinov2Features(args.assets, device='cuda')) if args.model == 'baseline'
               else RoMaMatcher(cropped=None if args.model=='roma_aligned' else args.model=='roma_crop',
                                align_roll=args.align_roll or args.model=='roma_aligned'))
    report = dict(model=args.model, sampling=args.sampling,align_roll=args.align_roll or args.model=='roma_aligned', manifest_sha256=hashlib.sha256((args.input/'manifest.json').read_bytes()).hexdigest(),
                  cases=[], geometry=dict(pixel_sigma_px=2., min_ray_angle_deg=5., max_reprojection_px=4., max_std_m=.020),
                  source_hashes={Path(inspect.getfile(obj)).name:
                                 hashlib.sha256(Path(inspect.getfile(obj)).read_bytes()).hexdigest()
                                 for obj in (VisibleMatcher, RoMaMatcher, triangulate_point)})
    for case in manifest['cases']:
        path = args.input/case['packet']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        with np.load(path) as data:
            images, masks = [data['rgb_'+s] for s in ('a','b')], [data['mask_'+s] for s in ('a','b')]
        views = [calibrated_view(c) for c in case['cameras']]
        start = time.monotonic()
        queries = (seeds(masks[0], limit=64) if args.sampling == 'uniform' else
                   np.asarray(matcher.support_seeds(views, images, masks)).reshape(-1, 2))
        fits = [matcher.match(views, images, masks, q) for q in queries]
        torch.cuda.synchronize()
        row = dict(id=case['id'], queries_rc=queries.tolist(), fits=fits, seconds=time.monotonic()-start)
        report['cases'].append(row)
        report['peak_allocated_mib'] = torch.cuda.max_memory_allocated()/1024**2
        write_json(args.out, report)
        print(args.model, case['id'], sum(f['status']=='ok' for f in fits), '/',len(fits),
              round(row['seconds'], 2), flush=True)


if __name__ == '__main__':
    main()
