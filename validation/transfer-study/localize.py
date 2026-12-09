"""Frozen-input, pretrained localization comparison. No action or truth is read."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import traceback
import numpy as np
from adapters import DenseMatcher, sample_matches
from common import GEOMETRY, evaluate_matches, sha256, write_json
from pyrualean.dinov2_cube import Dinov2CubeLocator
from pyrualean.openvl_geometry import calibrated_view


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['dinov2', 'roma', 'romav2'], required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--assets', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    import torch
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise SystemExit('This experiment requires the authorized GPU')
    torch.cuda.reset_peak_memory_stats()
    manifest = json.loads((a.dataset / 'manifest.json').read_text())
    report = dict(model=a.model, device=torch.cuda.get_device_name(), torch=torch.__version__,
        manifest_sha256=sha256(a.dataset / 'manifest.json'), geometry=GEOMETRY,
        caveats=manifest['caveats'], initialization_s=None, cases=[], pair_inference=[])
    begin = time.perf_counter()
    try:
        model = Dinov2CubeLocator(a.assets, device='cuda') if a.model == 'dinov2' else DenseMatcher(a.model)
        if a.model == 'dinov2':
            # Eager load for a comparable initialization measurement.
            from pyrualean.dinov2_cube import load_encoder
            model.encoder = load_encoder(a.assets).to('cuda')
            report['weights_sha256'] = sha256(a.assets / 'map-verified.safetensors')
        else:
            report['settings'] = model.settings
        torch.cuda.synchronize()
        report['initialization_s'] = time.perf_counter() - begin
    except Exception:
        report['initialization_error'] = traceback.format_exc()
        report['cases'] = [dict(id=c['id'], status='error', reason='initialization_failed') for c in manifest['cases']]
        write_json(a.out, report)
        raise
    cache, scene = {}, None
    for case in manifest['cases']:
        row = dict(id=case['id'], scene=case['scene'], query=case['query'], target=case['target'])
        started = time.perf_counter()
        try:
            path = a.dataset / case['packet']
            if sha256(path) != case['sha256']:
                raise ValueError('Input packet SHA256 changed')
            with np.load(path, allow_pickle=False) as data:
                packet = dict(data)
            query = packet['query_rc']
            if not len(query):
                row.update(status='unknown', reason='empty_source_interior')
            elif a.model == 'dinov2':
                if 'stack_blocks' not in case['scene']:
                    row.update(status='unsupported', reason='cube_specialist_outside_domain')
                else:
                    fit = model.locate([calibrated_view(c) for c in case['cameras']],
                                       [packet['rgb_a'], packet['rgb_b']], packet['mask_a'])
                    row['native'] = fit
                    row['points'] = []
                    if fit['status'] == 'ok':
                        if not np.allclose(fit['source_rc'], query[0]):
                            raise ValueError('Baseline and dense matcher must use the same anchor')
                        row['points'] = evaluate_matches(case, packet, query[:1], [fit['wrist_rc']])
                    row.update(status='ok' if row['points'] and row['points'][0]['status'] == 'ok' else 'unknown',
                               reason=fit.get('reason') if not row['points'] else row['points'][0].get('reason'))
                    row['filter'] = 'native_cube_checks_then_common_mask_and_geometry; no learned roundtrip score'
            else:
                if scene != case['scene']:
                    cache, scene = {}, case['scene']
                key = case['camera']
                if key not in cache:
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    fields = model.match(packet['rgb_a'], packet['rgb_b'])
                    torch.cuda.synchronize()
                    report['pair_inference'].append(dict(scene=scene, camera=key, seconds=time.perf_counter()-t))
                    cache[key] = tuple(x.detach().cpu() for x in fields)
                rc_b, confidence, cycle = sample_matches(cache[key], query, packet['rgb_a'].shape[:2], packet['rgb_b'].shape[:2])
                row['geometry_only'] = evaluate_matches(case, packet, query, rc_b)
                row['points'] = evaluate_matches(case, packet, query, rc_b, confidence, cycle)
                row.update(status=row['points'][0]['status'], reason=row['points'][0].get('reason'))
                row['filter'] = 'confidence>=.2; roundtrip<=1.5px; common_mask_and_geometry'
            torch.cuda.synchronize()
            row['elapsed_s'] = time.perf_counter() - started
        except Exception:
            row.update(status='error', reason='inference_failed', error=traceback.format_exc())
        report['cases'].append(row)
        report['status_counts'] = dict(Counter(c['status'] for c in report['cases']))
        report['peak_gpu_allocated_mib'] = torch.cuda.max_memory_allocated() / 1024**2
        write_json(a.out, report)
        print(a.model, row['id'], row['status'], row.get('reason'), flush=True)
    if any(c['status'] == 'error' for c in report['cases']):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
