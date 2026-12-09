"""Freeze sensor-only inputs; never export simulator object poses as model inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from pycocotools import mask as rle
from common import seeds, sha256, write_json
from pyrualean.dinov2_cube import cube_faces
from pyrualean.openvl_geometry import calibrated_view


def prepare(fixtures, candidates, out):
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((candidates / 'index.json').read_text())
    cases = []
    for scene in sorted({x['scene'] for x in index}):
        folder = fixtures / scene
        manifest = json.loads((folder / 'manifest.json').read_text())
        rgb_a = np.array(Image.open(folder / 'cam_head.png').convert('RGB'))
        for i, target in enumerate(manifest['targets']):
            mask_a = rle.decode(target['mask_rle']).astype(bool)
            hypotheses = (cube_faces(calibrated_view(manifest['cameras']['cam_head']), mask_a)
                          if 'cube' in target['query'].lower() else [])
            # Exact production cube seed, shared by all models. No 3D label involved.
            anchor = max(hypotheses, key=lambda f: f.iou).rc if hypotheses else None
            query_rc = seeds(mask_a, anchor)
            for camera in ('cam_left_wrist', 'cam_right_wrist'):
                entry = next(x for x in index if (x['scene'], x['camera'], x['query']) ==
                             (scene, camera, target['query']))
                rgb_b = np.array(Image.open(folder / f'{camera}.png').convert('RGB'))
                if hashlib.sha256(rgb_b.tobytes()).hexdigest() != entry['rgb_sha256']:
                    raise ValueError(f'Frozen candidate RGB mismatch: {scene}/{camera}')
                with np.load(candidates / entry['file']) as data:
                    masks_b = data['masks'].astype(bool)
                name = f'{scene}-{i}-{camera}.npz'
                np.savez_compressed(out / name, rgb_a=rgb_a, rgb_b=rgb_b,
                                    mask_a=mask_a, masks_b=masks_b, query_rc=query_rc)
                cases.append(dict(id=name[:-4], scene=scene, camera=camera, target=target['id'],
                    query=target['query'], packet=name, sha256=sha256(out / name),
                    cameras=[manifest['cameras'][c] for c in ('cam_head', camera)],
                    table_z_m=manifest['table_z_m'], cube_eligible=bool(hypotheses),
                    seed_method='production_cube_top' if hypotheses else 'mask_interior',
                    source_manifest_sha256=sha256(folder / 'manifest.json'),
                    candidates_sha256=sha256(candidates / entry['file']),
                    calibration_source=manifest.get('calibration_source'), truth=None))
    write_json(out / 'manifest.json', dict(version=1, cases=cases,
        caveats=['Target masks contain same-class candidates, not verified instance identities.',
                 'No 3D truth; accepted geometry must not be called accuracy.']))
    print(f'{len(cases)} cases; {sum(c["cube_eligible"] for c in cases)} cube-eligible', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('fixtures', 'candidates', 'out'):
        p.add_argument('--' + k, type=Path, required=True)
    a = p.parse_args()
    prepare(a.fixtures, a.candidates, a.out)
