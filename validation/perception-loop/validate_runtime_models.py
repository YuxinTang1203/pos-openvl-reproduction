"""Real SAM3/RoMa and optional CoTracker smoke check in one GPU process, without labels."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.openvl_geometry import calibrated_view
from pyrualean.roma_correspondence import RoMaMatcher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--tracker-checkpoint', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    manifest = json.loads((args.input/'manifest.json').read_text())
    case = manifest['cases'][-1]
    packet = args.input/case['packet']
    assert hashlib.sha256(packet.read_bytes()).hexdigest() == case['sha256']
    with np.load(packet) as data:
        images = [data['rgb_'+side] for side in ('a', 'b')]
        masks = [data['mask_'+side] for side in ('a', 'b')]
    views = [calibrated_view(view) for view in case['cameras']]
    started = time.monotonic()
    sam = LocalSam3(args.checkpoint)
    report = dict(case=case['id'], packet_sha256=case['sha256'], checks=[])
    def segment(index):
        distances = cv2.distanceTransform(masks[index].astype(np.uint8), cv2.DIST_L2, 3)
        point = list(map(int, np.unravel_index(distances.argmax(), distances.shape)))
        result = sam.segment(images[index], point=point)
        report['checks'].append(dict(model='sam3', found=result.found,
            matmul_precision=torch.get_float32_matmul_precision(),
            mask_pixels=int(result.mask.sum()) if result.found else 0))
        assert result.found, result.reason
    segment(0)
    precision = torch.get_float32_matmul_precision()
    matcher = RoMaMatcher()
    queries = matcher.support_seeds(views, images, masks)
    fits = [matcher.match(views, images, masks, point) for point in queries]
    report['checks'].append(dict(model='roma', queried=len(queries),
        measured=sum(fit['status']=='ok' for fit in fits),
        restored_precision=torch.get_float32_matmul_precision()))
    assert torch.get_float32_matmul_precision() == precision
    segment(1)
    if args.tracker_checkpoint is not None:
        from pyrualean.cotracker_tracking import track_clip
        # Repeated RGB tests coexistence and dtype handling, never motion accuracy.
        clip=np.repeat(images[0][None],10,axis=0)
        xy,visible=track_clip(clip,np.asarray(queries)[:,::-1],
                             checkpoint=args.tracker_checkpoint,device='cuda')
        report['checks'].append(dict(model='cotracker3',frames=len(clip),queries=len(queries),
            output_shape=list(xy.shape),reported_visible_at_end=int(visible[-1].sum()),
            input_scope='Repeated RGB for integration only'))
        segment(0)
    torch.cuda.synchronize()
    report.update(status='passed', seconds=time.monotonic()-started,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                  note='Integration smoke only; accepted points are not accuracy labels.')
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
