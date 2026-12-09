"""Optional CoTracker3 completed-clip backend; never downloads code or weights."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import os
import numpy as np

_LOCK = Lock()  # Online predictor holds mutable state between windows.


@lru_cache(maxsize=1)
def _model(checkpoint, device):
    from cotracker.predictor import CoTrackerOnlinePredictor
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    return CoTrackerOnlinePredictor(checkpoint=checkpoint, window_len=16).to(device).eval()


def track_clip(video, seeds_xy, *, checkpoint=None, device=None):
    """Return T,N,2 image coordinates and T,N *visible* flags, not occluded predictions.

    Uses the online checkpoint on a completed short clip. This is not streaming
    action control. Original frames and their order are preserved without padding.
    """
    video, seeds = np.asarray(video), np.asarray(seeds_xy, dtype=np.float32).reshape(-1, 2)
    if (video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8
            or not 3 <= len(video) <= 64 or not len(seeds)):
        raise ValueError('Expected 3..64 RGB uint8 frames and nonempty XY queries')
    height, width = video.shape[1:3]
    if (not np.isfinite(seeds).all() or (seeds < 0).any()
            or (seeds >= [width, height]).any()):
        raise ValueError('Queries outside first frame')
    checkpoint = checkpoint or os.environ.get('PYRUA_COTRACKER_CHECKPOINT')
    if not checkpoint:
        raise ValueError('Set PYRUA_COTRACKER_CHECKPOINT to local scaled_online.pth')
    import torch
    device = device or os.environ.get('PYRUA_COTRACKER_DEVICE', 'cpu')
    with _LOCK, torch.inference_mode():
        model = _model(str(Path(checkpoint).resolve()), device)
        tensor = torch.from_numpy(np.ascontiguousarray(video)).to(device).float().permute(0, 3, 1, 2)[None]
        query = torch.as_tensor(np.c_[np.zeros(len(seeds)), seeds], device=device, dtype=torch.float32)[None]
        model(tensor[:, :1], is_first_step=True, queries=query, add_support_grid=True)
        tracks = vis = None
        for start in range(0, max(1, len(video) - model.step), model.step):
            tracks, vis = model(tensor[:, start:start + 2 * model.step], is_first_step=False,
                                add_support_grid=True)
        if tracks is None or tracks.shape[1] < len(video):
            raise RuntimeError('Incomplete CoTracker clip output')
        xy = tracks[0, :len(video)].cpu().numpy()
        visible = vis[0, :len(video)].cpu().numpy()
    if xy.shape != (len(video), len(seeds), 2) or visible.shape != xy.shape[:2]:
        raise RuntimeError('Unexpected CoTracker query/output alignment')
    visible = ((visible > .5) & np.isfinite(xy).all(axis=2) & (xy >= 0).all(axis=2)
               & (xy < [width, height]).all(axis=2))
    # A tracker changing query order or pixel convention cannot establish identity.
    if not np.allclose(xy[0], seeds, atol=1.0):
        raise RuntimeError('CoTracker first-frame query mismatch')
    return xy, visible
