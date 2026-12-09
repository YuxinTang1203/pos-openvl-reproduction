"""GPU replay of category-independent correspondence on frozen RGB inputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from pyrualean.dinov2_features import Dinov2Features
from pyrualean.visible_correspondence import VisibleMatcher
from pyrualean.openvl_geometry import calibrated_view


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('A GPU is required for this replay')
    torch.set_num_threads(3)
    matcher = VisibleMatcher(Dinov2Features(a.assets, device='cuda'))
    manifest = json.loads((a.dataset/'manifest.json').read_text())
    import inspect
    from pyrualean import visible_correspondence, dinov2_features, phase_geometry, openvl_geometry
    paths = [Path(inspect.getfile(m)) for m in (visible_correspondence, dinov2_features, phase_geometry, openvl_geometry)]
    paths += [Path(__file__), a.dataset/'manifest.json']
    source_hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    report = dict(source_hashes=source_hashes, model='shared_dinov2_visible_correspondence', device=torch.cuda.get_device_name(),
                  category_rules=False, cases=[], caveats=[
                      'Candidate masks in this frozen dataset are not verified instance associations.',
                      'This measures correspondence coverage and rejection, not physical success or metric accuracy.',
                      'No depth, simulator object state or ground truth is used for perception.'])
    for case in manifest['cases']:
        path = a.dataset/case['packet']
        if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
            raise RuntimeError('Changed input packet')
        with np.load(path, allow_pickle=False) as data:
            packet = dict(data)
        row = dict(id=case['id'], scene=case['scene'], query=case['query'], points=[])
        begin = time.monotonic()
        views = [calibrated_view(c) for c in case['cameras']]
        masks = packet['masks_b']
        # Evaluate each candidate independently. Multiple plausible masks are
        # ambiguous, never a union that silently merges different instances.
        for seed in packet['query_rc'][:5]:
            fits = [matcher.match(views, [packet['rgb_a'], packet['rgb_b']],
                                   [packet['mask_a'], mask], seed) for mask in masks]
            good = [f for f in fits if f['status'] == 'ok']
            fit = (good[0] if len(good) == 1 else dict(status='unknown', reason=(
                'ambiguous_target_instance' if len(good) > 1 else
                fits[0]['reason'] if fits else 'no_target_candidate')))
            row['points'].append(fit)
        row.update(elapsed_s=time.monotonic()-begin, target_candidate_count=len(masks),
                   status='ok' if any(f['status']=='ok' for f in row['points']) else 'unknown')
        report['cases'].append(row)
        report['pair_counts'] = dict(Counter(c['status'] for c in report['cases']))
        report['point_rejections'] = dict(Counter(f.get('reason') for c in report['cases']
                                                  for f in c['points'] if f['status']!='ok'))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(case['id'], row['status'], round(row['elapsed_s'], 2), flush=True)


if __name__ == '__main__':
    main()
