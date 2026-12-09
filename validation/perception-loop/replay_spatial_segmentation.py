"""Compare existing text and projected coarse-position SAM prompts on saved RGB.

Reads only exited-run RGB, public robot state and previous localization outputs.
No simulator geometry, asset labels or depth enter either prompting method.
Masks are diagnostic candidates, not automatic instance-identity confirmations.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts.sam3_local import LocalSam3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert (a.episode/'result.json').exists()
    states = {}
    for f in (a.episode/'openvl_visual').glob('visual_history_state*.json'):
        d = json.loads(f.read_text())
        if d.get('relation') == 'returned_action_observation':
            states[d['environment_steps']] = d['value']
    state = states[a.step]
    center, prompt, used = None, None, 0
    for line in (a.episode/'calls.jsonl').read_text().splitlines():
        row = json.loads(line)
        used += row.get('env_steps') or 0
        if used > a.step:
            break
        if row['tool'] in ('locate', 'locate_mask'):
            prompt = row['kwargs'].get('text_prompt', prompt)
            if row['summary'].get('center_xyz') is not None:
                center = row['summary']['center_xyz']
    assert center is not None and prompt
    a.out.mkdir(parents=True, exist_ok=False)
    report = dict(scope=__doc__, episode=str(a.episode), step=a.step,
                  prior_center_xyz_m=center, text_prompt=prompt, views=[])
    sam = LocalSam3()
    for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        image = np.array(Image.open(a.episode/'steps'/f"{state['step']:04d}"/(camera+'.png')).convert('RGB'))
        hand = state['left' if 'left' in camera else 'right']
        view = sight.head_view() if camera == 'cam_head' else sight.wrist_view(hand['eef_pos']+hand['eef_quat'])
        r, c, depth = map(float, view.project(np.asarray(center)))
        inside = depth > 0 and 0 <= r < view.shape[0] and 0 <= c < view.shape[1]
        row = dict(camera=camera, projected_rc=[r,c], in_frame=inside, methods={})
        methods = [('text', dict(text_prompt=prompt))]
        if inside:
            methods.append(('point', dict(point=[round(r),round(c)])))
        for method, query in methods:
            started = time.monotonic()
            result = sam.segment(image, **query)
            mask = np.asarray(result.mask, bool) if result.found else np.zeros(view.shape,bool)
            np.save(a.out/f'{camera}-{method}.npy', mask)
            overlay = image.copy()
            overlay[mask] = (.6*overlay[mask]+.4*np.array([0,255,0])).astype(np.uint8)
            if inside:
                cv2.drawMarker(overlay, (round(c),round(r)), (255,0,0), cv2.MARKER_CROSS, 14, 2)
            Image.fromarray(overlay).save(a.out/f'{camera}-{method}.jpg')
            row['methods'][method] = dict(found=result.found, score=result.score,
                pixels=int(mask.sum()), seconds=time.monotonic()-started, reason=result.reason)
        report['views'].append(row)
        print(json.dumps(row), flush=True)
    (a.out/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
