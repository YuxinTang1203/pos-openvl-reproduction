"""Exercise the runtime adapter on existing RGB; no grasp truth is inferred."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as rle
from pyrualean.cotracker_tracking import track_clip

p = argparse.ArgumentParser()
p.add_argument('--clip', type=Path, required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--device', default='cpu')
a = p.parse_args()
manifest = json.loads((a.clip / 'manifest.json').read_text())
paths = sorted(a.clip.glob('[0-9][0-9][0-9].png'))
video = np.stack([np.asarray(Image.open(f).convert('RGB')) for f in paths])
assert len(video) == manifest['frames']
mask = rle.decode(manifest['track']['mask_rle'])
interior = cv2.erode(mask, np.ones((5, 5), np.uint8))
seeds = cv2.goodFeaturesToTrack(cv2.cvtColor(video[0], cv2.COLOR_RGB2GRAY), 60, .008, 4, mask=interior)
if seeds is None or len(seeds) < 5:
    raise RuntimeError('No runtime-compatible query points')
report = dict(purpose='runtime_adapter_unlabeled_replay', device=a.device, frames=len(video), seeds=len(seeds),
              accuracy=None, grasp_success=None, runs=[],
              checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
              frame_sha256=[hashlib.sha256(f.read_bytes()).hexdigest() for f in paths])
a.out.mkdir(parents=True, exist_ok=True)
for i in range(2):
    started = time.perf_counter()
    xy, visible = track_clip(video, seeds[:, 0], checkpoint=a.checkpoint, device=a.device)
    report['runs'].append(dict(seconds=time.perf_counter()-started,
        output_shape=list(xy.shape), visible_per_frame=visible.sum(axis=1).tolist(),
        continuous_visible_per_frame=np.logical_and.accumulate(visible).sum(axis=1).tolist()))
    np.savez_compressed(a.out / f'tracks-{i}.npz', xy=xy, visible=visible, seeds_xy=seeds[:, 0])
(a.out / 'report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report['runs']))
