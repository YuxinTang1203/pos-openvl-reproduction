"""Summarize coverage, never reinterpret unlabeled geometric checks as accuracy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from common import sha256, write_json


def summarize(root):
    reports = {name: json.loads((root / f'{name}.json').read_text()) for name in ('dinov2', 'roma', 'romav2')}
    hashes = {r['manifest_sha256'] for r in reports.values()}
    id_sets = [{c['id'] for c in r['cases']} for r in reports.values()]
    if len(hashes) != 1 or any(ids != id_sets[0] for ids in id_sets):
        raise ValueError('Models did not evaluate identical input cases')
    output = dict(manifest_sha256=hashes.pop(), localization={}, accuracy_3d=None,
                  target_identity_accuracy=None, short_lift_success_accuracy=None)
    manifest_path = root / 'dataset/manifest.json'
    if sha256(manifest_path) != output['manifest_sha256']:
        raise ValueError('Dataset manifest changed after inference')
    manifest = json.loads(manifest_path.read_text())
    candidates = []
    for case in manifest['cases']:
        packet = root / 'dataset' / case['packet']
        if sha256(packet) != case['sha256']:
            raise ValueError('Dataset packet changed after inference')
        with np.load(packet, allow_pickle=False) as data:
            candidates.append(dict(id=case['id'], cube=case['scene'].startswith('stack_blocks'),
                                   count=len(data['masks_b'])))
    output['target_candidate_support'] = dict(
        total=len(candidates), empty=sum(c['count'] == 0 for c in candidates),
        cube_total=sum(c['cube'] for c in candidates),
        cube_empty=sum(c['cube'] and c['count'] == 0 for c in candidates),
        note='Missing frozen candidates may be a detector miss or nonvisibility; neither is labeled.')
    for name, report in reports.items():
        cases = report['cases']
        cubes = [c for c in cases if c['scene'].startswith('stack_blocks')]
        pair_times = [x['seconds'] for x in report.get('pair_inference', [])]
        output['localization'][name] = dict(
            cases=len(cases), cube_cases=len(cubes), status_counts=dict(Counter(c['status'] for c in cases)),
            cube_anchor_accepted=sum(c['status'] == 'ok' for c in cubes),
            all_anchor_accepted=sum(c['status'] == 'ok' for c in cases),
            native_cube_accepted=sum(c.get('native', {}).get('status') == 'ok' for c in cubes) if name == 'dinov2' else None,
            anchor_rejection_counts=dict(Counter(c.get('reason') or c['status'] for c in cases if c['status'] != 'ok')),
            cases_with_five_accepted_points=sum(sum(p['status'] == 'ok' for p in c.get('points', [])) >= 5 for c in cases) if name != 'dinov2' else None,
            geometry_only_cube_anchors=sum(bool(c.get('geometry_only')) and c['geometry_only'][0]['status']=='ok' for c in cubes) if name != 'dinov2' else None,
            initialization_s=report['initialization_s'],
            first_pair_s=pair_times[0] if pair_times else None,
            later_pair_median_s=float(np.median(pair_times[1:])) if len(pair_times)>1 else None,
            peak_gpu_allocated_mib=report['peak_gpu_allocated_mib'], results_sha256=sha256(root / f'{name}.json'))
    output['tracking'] = json.loads((root / 'tracking/results.json').read_text())
    output['caveats'] = [
        'Acceptance is coverage under geometric and candidate-mask filters, not 3D or identity accuracy.',
        'DINOv2 is evaluated on 12 cube pairs; the other 24 pairs are outside its intended domain.',
        'DINOv2 uses its native cube/photometric checks; dense models additionally use confidence and roundtrip checks. Scores are not calibrated across models.',
        'The only available contact clip is not a short lift and has no trajectory or visibility labels.',
        'CoTracker visibility/retention is model output, not correct-track count.',
        'No production verifier versus MV-TAP/CoTracker lift comparison or robot task trial was performed.',
        'Timings exclude download; initialization includes model loading and may include checkpoint hashing. Dense pair inference is shared across objects; DINOv2 case timing is not directly comparable.'
    ]
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    write_json(a.out, summarize(a.results))
