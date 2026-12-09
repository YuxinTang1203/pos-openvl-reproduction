"""Compare the frozen old matcher and current matcher on identical inputs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'source/src'))
from pyrualean.visible_correspondence import VisibleMatcher
from pyrualean.openvl_geometry import calibrated_view


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


prior = module('pyrualean.matching_r5', ROOT/'validation/perception-loop/baselines/matching_r5.py')
fixture = module('matching_geometry_fixture', ROOT/'source/tests/test_visible_correspondence.py')


class FrozenFeatures:
    def __init__(self, data):
        self.rows = {hashlib.sha256(data['rgb_'+s].tobytes()).digest():
                     (data['rc_'+s], data['features_'+s]) for s in ('a', 'b')}

    def region_features(self, image, mask):
        return self.rows[hashlib.sha256(image.tobytes()).digest()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frozen', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report = dict(synthetic=[], recorded=[], caveats=[
        'Synthetic cases use known descriptors to isolate the matcher; they do not measure DINO accuracy.',
        'Recorded cases share frozen SAM3 masks and GPU DINO features; instance selection is annotated.',
        'Accepted matches alone are not evidence of metric accuracy or manipulation success.'])
    for scale, roll in [(1., 35.), (2.5, 0.), (2.5, 35.), (3.5, -40.)]:
        views, images, masks, features, seed, expected = fixture.perspective_pair(scale, roll)
        row = dict(scale=scale, roll_deg=roll, expected_xyz_m=expected.tolist())
        for name, cls in [('before', prior.VisibleMatcher), ('after', VisibleMatcher)]:
            start = time.monotonic()
            fit = cls(features).match(views, images, masks, seed)
            row[name] = dict(fit=fit, elapsed_s=time.monotonic()-start,
                error_mm=(float(1000*np.linalg.norm(np.subtract(fit['xyz_m'], expected)))
                          if fit['status']=='ok' else None))
        report['synthetic'].append(row)
    if a.frozen:
        manifest = json.loads((a.frozen/'manifest.json').read_text())
        old_seeds = {'92-purple': [[136.515,316.305],[176,343],[176,292],[106,342],[106,293]],
                     '116-purple': [[119.75,236.43],[169,204],[170,265],[104,192],[93,270]]}
        for case in manifest['cases']:
            path = a.frozen/case['packet']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
            with np.load(path) as data:
                data = dict(data)
            views = [calibrated_view(c) for c in case['cameras']]
            images, masks = [data['rgb_'+s] for s in ('a','b')], [data['mask_'+s] for s in ('a','b')]
            seeds = old_seeds.get(case['id'], [case['annotation_rc'][0], [125,315], [175,315], [125,345], [175,345]])
            row = dict(id=case['id'], packet_sha256=case['sha256'], seeds_rc=seeds)
            for name, cls in [('before', prior.VisibleMatcher), ('after', VisibleMatcher)]:
                matcher = cls(FrozenFeatures(data))
                start = time.monotonic()
                fits = [matcher.match(views, images, masks, seed) for seed in seeds]
                row[name] = dict(fits=fits, elapsed_s=time.monotonic()-start,
                                 accepted=sum(f['status']=='ok' for f in fits))
            report['recorded'].append(row)
    report['source_hashes'] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [ROOT/'source/src/pyrualean/visible_correspondence.py',
                     ROOT/'validation/perception-loop/baselines/matching_r5.py', Path(__file__)]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for name in ('before','after'):
        values = [r[name]['error_mm'] for r in report['synthetic'] if r[name]['error_mm'] is not None]
        print(name, 'synthetic', len(values), '/ 4', 'errors_mm', np.round(values, 2).tolist(), flush=True)
    for row in report['recorded']:
        print(row['id'], {v: row[v]['accepted'] for v in ('before','after')}, flush=True)


if __name__ == '__main__':
    main()
