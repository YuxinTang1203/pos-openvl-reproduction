"""Freeze visible annotated instances from completed episodes, without reading truth."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.hosts import robodojo_sight as sight


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    annotations = json.loads(a.annotations.read_text())
    frames, states = {}, {}
    sam = LocalSam3()
    for key, entry in annotations['frames'].items():
        episode = Path(entry['episode'])
        if not (episode/'result.json').exists():
            raise ValueError('Only completed episodes are permitted')
        if episode not in states:
            states[episode] = {}
            for f in (episode/'openvl_visual').glob('visual_history_state*.json'):
                row = json.loads(f.read_text())
                if row.get('relation') == 'returned_action_observation':
                    states[episode][row['environment_steps']] = row['value']
        state = states[episode][entry['step']]
        camera = entry['camera']
        image = np.array(Image.open(episode/'steps'/f"{state['step']:04d}"/(camera+'.png')).convert('RGB'))
        if camera == 'cam_head':
            view = sight.head_view()
        else:
            hand = state['left' if 'left' in camera else 'right']
            view = sight.wrist_view(hand['eef_pos']+hand['eef_quat'])
        result = sam.segment(image, point=entry['click_rc'])
        mask = np.zeros(image.shape[:2], bool) if not result.found else result.mask.astype(bool)
        frames[key] = (image, mask, dict(shape=view.shape,
            intrinsic_matrix=[[view.fx,0,view.cx],[0,view.fy,view.cy],[0,0,1]], extrinsic_matrix=view.pose.tolist()))
        print(key, 'mask pixels', int(mask.sum()), flush=True)
    cases = []
    for pair in annotations['pairs']:
        name, refs = pair['id'], pair['frames']
        first, second = [frames[key] for key in refs]
        path = a.out/(name+'.npz')
        np.savez_compressed(path, rgb_a=first[0], rgb_b=second[0], mask_a=first[1], mask_b=second[1])
        cases.append(dict(id=name, packet=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          cameras=[first[2], second[2]], reference_cases=refs))
    (a.out/'manifest.json').write_text(json.dumps(dict(cases=cases, annotations=annotations,
        annotation_sha256=hashlib.sha256(a.annotations.read_bytes()).hexdigest(),
        scope='Conditional instance-selection benchmark; all annotated pairs retained, no simulator truth read.'), indent=2))


if __name__ == '__main__':
    torch.set_num_threads(3)
    main()
