"""Compare causal LK and official CoTracker3 on identical recorded RGB clips."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

from pyrualean.cotracker_tracking import track_clip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'transfer-study'))
from common import seeds, lk_track, sha256, write_json


def freeze(dataset, destination):
    manifest = json.loads((dataset/'manifest.json').read_text())
    destination.mkdir(parents=True, exist_ok=False)
    selections = [('tube0prior-27', 42), ('tube1prior-28', 43),
                  ('tube0prior-53', 67), ('tube1prior-40', 55)]
    clips = []
    for key, end in selections:
        entry = manifest['annotations']['frames'][key]
        camera, start = entry['camera'], entry['step']
        case = next(c for c in manifest['cases'] if key in c['reference_cases'])
        side = 'a' if case['reference_cases'][0] == key else 'b'
        with np.load(dataset/case['packet']) as data:
            mask, reference = data['mask_'+side], data['rgb_'+side]
        video_file = next((Path(entry['episode'])/'bench/eval_result').rglob('*'+camera+'*.mp4'))
        cap = cv2.VideoCapture(str(video_file))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        video = []
        for step in range(start, end+1):
            ok, image = cap.read()
            if not ok:
                raise ValueError('Incomplete recorded clip')
            video.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        cap.release()
        video = np.stack(video)
        difference = float(np.mean(np.abs(video[0].astype(float)-reference)))
        if difference > 5:
            raise ValueError('Video start does not align with the recorded sensor image')
        path = destination/(key+'.npz')
        np.savez_compressed(path, video=video, mask=mask)
        clips.append(dict(id=key, packet=path.name, sha256=sha256(path), camera=camera,
            native_steps=list(range(start,end+1)), episode=entry['episode'],
            first_png_video_mean_absolute_difference=difference,
            video_sha256=sha256(video_file), seed_source='Frozen SAM3 mask at the aligned first frame'))
    write_json(destination/'manifest.json', dict(clips=clips,
        caveats=['Video is compressed; native frame index checked against public PNGs.',
                 'No object poses, meshes or depth exported to tracking inputs.']))


def benchmark(dataset, checkpoint, out, anchor_report=None):
    torch.set_num_threads(3)
    manifest = json.loads((dataset/'manifest.json').read_text())
    result = dict(manifest_sha256=sha256(dataset/'manifest.json'), checkpoint_sha256=sha256(checkpoint), clips=[])
    anchors = {} if anchor_report is None else {c['id']:c for c in json.loads(anchor_report.read_text())['cases']}
    result['queries'] = ('Accepted runtime anchors at the first frame, no future frames'
        if any('anchor_xyz_m' in c for c in manifest['clips']) else
        'uniform SAM interior' if anchor_report is None else 'earlier RoMa reconstructed anchors, no future frames')
    if anchor_report is not None:
        result['anchor_report_sha256'] = sha256(anchor_report)
    for case in manifest['clips']:
        path = dataset/case['packet']
        assert sha256(path) == case['sha256']
        with np.load(path) as data:
            video = data['video']
            mask = data['mask'] if 'mask' in data else None
        fits = []
        if 'anchor_xyz_m' in case:
            queries = np.asarray(case['queries_rc']).reshape(-1,2)
            fits = [dict(xyz_m=point) for point in case['anchor_xyz_m']]
        elif anchor_report is None:
            queries = seeds(mask, limit=64)
        else:
            # Only matches ending at this clip's first frame may seed it.
            prior = {'tube0prior-53':'tube0prior-40-53', 'tube1prior-40':'tube1prior-34-40'}
            fits = [f for f in anchors.get(prior.get(case['id']),{}).get('fits',[]) if f['status']=='ok']
            queries = np.asarray([f['target_rc'] for f in fits]).reshape(-1,2)
        row = dict(id=case['id'], queries_rc=queries.tolist(), models={},
                   anchor_xyz_m=[f['xyz_m'] for f in fits])
        for name in ('lk', 'cotracker3'):
            started = time.monotonic()
            if not len(queries):
                xy, visible = np.empty((len(video),0,2)), np.empty((len(video),0),bool)
            elif name == 'lk':
                xy, visible = lk_track(video, queries)
            else:
                xy, visible = track_clip(video, queries[:, ::-1], checkpoint=checkpoint, device='cuda')
                torch.cuda.synchronize()
            row['models'][name] = dict(xy=xy.tolist(), visible=visible.tolist(), seconds=time.monotonic()-started)
            print(case['id'], name, 'visible at end', int(visible[-1].sum()), flush=True)
        result['clips'].append(row)
        write_json(out, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--freeze-from', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--anchor-report', type=Path)
    a = p.parse_args()
    if a.freeze_from:
        freeze(a.freeze_from, a.dataset)
    else:
        benchmark(a.dataset, a.checkpoint, a.out, a.anchor_report)
