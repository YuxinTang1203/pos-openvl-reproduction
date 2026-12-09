"""Same selected object points, causal LK versus pretrained CoTracker3 online.

The provided contact clip has no trajectory/visibility or grasp truth. It tests
execution, track retention and latency only, never grasp success accuracy.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from pycocotools import mask as rle
from adapters import online_track
from common import lk_track, seeds, sha256, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--clip', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    import torch
    from cotracker.predictor import CoTrackerOnlinePredictor
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise SystemExit('CoTracker experiment requires an authorized GPU')
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((a.clip / 'manifest.json').read_text())
    frames = sorted(a.clip.glob('[0-9][0-9][0-9].png'))
    if len(frames) != manifest['frames']:
        raise ValueError('Incomplete clip')
    video = np.stack([np.array(Image.open(f).convert('RGB')) for f in frames])
    mask = rle.decode(manifest['track']['mask_rle']).astype(bool)
    queries = seeds(mask, limit=64)
    if not len(queries):
        raise ValueError('Empty selected object')
    report = dict(clip='contact_clip', purpose='unlabeled_tracking_sanity_only', frames=len(video),
                  manifest_sha256=sha256(a.clip / 'manifest.json'), frame_sha256=[sha256(f) for f in frames],
                  query_rc=queries.tolist(), accuracy=None, grasp_success=None, models={})
    for name in ('lk', 'cotracker3_online'):
        init = time.perf_counter()
        if name != 'lk':
            model = CoTrackerOnlinePredictor(checkpoint=str(a.checkpoint), window_len=16).cuda().eval()
            torch.cuda.synchronize()
        init_s = time.perf_counter() - init
        torch.cuda.reset_peak_memory_stats()
        runs = []
        for repeat in range(2):
            t = time.perf_counter()
            xy, visible = lk_track(video, queries) if name == 'lk' else online_track(model, video, queries)
            torch.cuda.synchronize()
            runs.append(time.perf_counter() - t)
        if xy.shape != (len(video), len(queries), 2) or visible.shape != xy.shape[:2]:
            raise ValueError(f'Track shape mismatch: {xy.shape}, {visible.shape}')
        finite = np.isfinite(xy).all(axis=2)
        bounds = (xy >= 0).all(axis=2) & (xy < np.array(video.shape[1:3][::-1])).all(axis=2)
        visible = visible & finite & bounds
        np.savez_compressed(a.out / f'{name}.npz', xy=xy, visible=visible, query_rc=queries)
        report['models'][name] = dict(initialization_s=init_s, cold_clip_s=runs[0], warm_clip_s=runs[1],
            visible_points_per_frame=visible.sum(axis=1).tolist(),
            final_visible_points=int(visible[-1].sum()),
            peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
            checkpoint_sha256=sha256(a.checkpoint) if name != 'lk' else None,
            execution='cpu_opencv' if name == 'lk' else 'gpu_online_checkpoint_completed_clip_replay')
        write_json(a.out / 'results.json', report)
        print(name, report['models'][name], flush=True)


if __name__ == '__main__':
    main()
