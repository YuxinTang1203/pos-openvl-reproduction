"""Post-replay evaluator: approximate surface error against recorded asset boxes.

Rounded edges differ from the box. This diagnostic is not exact mesh accuracy,
and no box/pose from this evaluator may enter a runtime perception decision.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from pyrualean.openvl_geometry import calibrated_view
from pyrualean.hosts.robodojo_kinematics import rot_from_quat


def first_surface(view, rc, position, rotation, bounds):
    origin = rotation.T @ (view.pos-position)
    direction = rotation.T @ view.rays(*rc)
    lower, upper = bounds
    near, far = -np.inf, np.inf
    for o, d, lo, hi in zip(origin, direction, lower, upper):
        if abs(d) < 1e-9:
            if not lo <= o <= hi:
                return None
            continue
        t = sorted(((lo-o)/d, (hi-o)/d))
        near, far = max(near, t[0]), min(far, t[1])
    if far < max(near, 0):
        return None
    return view.pos+view.rays(*rc)*max(near, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--frozen', type=Path, required=True)
    p.add_argument('--evaluator', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report = json.loads(a.report.read_text())
    cases = {c['id']: c for c in json.loads((a.frozen/'manifest.json').read_text())['cases']}
    truth = json.loads(a.evaluator.read_text())
    scored = []
    for row in report['recorded']:
        refs = cases[row['id']].get('reference_cases', [])
        actual = truth[refs[0] if refs else row['id']]
        view = calibrated_view(cases[row['id']]['cameras'][0])
        rotation = rot_from_quat(actual['orientation'])
        position = np.array(actual['position'])
        result = dict(id=row['id'])
        if refs:
            result['offline_object_translation_mm'] = float(1000*np.linalg.norm(
                np.subtract(truth[refs[1]]['position'], actual['position'])))
        for name in ('before', 'after'):
            errors = []
            for seed, fit in zip(row['seeds_rc'], row[name]['fits']):
                if fit['status'] != 'ok':
                    continue
                point = first_surface(view, seed, position, rotation, actual['bounds'])
                errors.append(None if point is None else float(1000*np.linalg.norm(np.subtract(fit['xyz_m'], point))))
            result[name] = dict(accepted=row[name]['accepted'], approximate_surface_error_mm=errors)
        scored.append(result)
    result = dict(metric='distance to first intersection of source ray with evaluator oriented asset box',
        caveat='Asset boxes approximate rounded geometry; not exact mesh error. This is post-replay scoring only.',
        cases=scored)
    a.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
