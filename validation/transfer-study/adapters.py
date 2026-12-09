"""Thin adapters to official pretrained matching and online tracking models."""
import numpy as np


def pixel_to_normalized(xy, shape):
    return (np.asarray(xy) + .5) / np.array(shape[::-1]) * 2 - 1


def normalized_to_pixel(xy, shape):
    return (np.asarray(xy) + 1) * np.array(shape[::-1]) / 2 - .5


def sample_field(field, xy_norm):
    import torch
    import torch.nn.functional as F
    if field.ndim == 2:
        field = field[..., None]
    if field.ndim == 3:
        field = field[None]
    grid = torch.as_tensor(xy_norm, device=field.device, dtype=field.dtype)[None, None]
    return F.grid_sample(field.permute(0, 3, 1, 2), grid, align_corners=False,
                         padding_mode='border')[0, :, 0].T.float().cpu().numpy()


def sample_matches(fields, query_rc, shape_a, shape_b):
    ab, ba, ca, cb = fields
    qa = pixel_to_normalized(query_rc[:, ::-1], shape_a)
    qb = sample_field(ab, qa)
    back = sample_field(ba, qb)
    confidence = np.minimum(sample_field(ca, qa)[:, 0], sample_field(cb, qb)[:, 0])
    outside = (np.abs(qb) > 1).any(axis=1) | ~np.isfinite(qb).all(axis=1)
    confidence[outside] = 0
    cycle = np.linalg.norm(normalized_to_pixel(back, shape_a) - query_rc[:, ::-1], axis=1)
    return normalized_to_pixel(qb, shape_b)[:, ::-1].copy(), confidence, cycle


class DenseMatcher:
    def __init__(self, name, device='cuda'):
        import torch
        torch.set_float32_matmul_precision('highest')
        self.name, self.device = name, device
        if name == 'roma':
            from romatch import roma_indoor
            self.model = roma_indoor(device=device, use_custom_corr=False, do_compile=False)
            self.settings = dict(checkpoint='roma_indoor', coarse=560, fine=864, symmetric=True)
        elif name == 'romav2':
            from romav2 import RoMaV2
            self.model = RoMaV2(RoMaV2.Cfg(setting='precise', compile=False))
            self.settings = dict(checkpoint='romav2.0.1', setting='precise', symmetric=True)
        else:
            raise ValueError(name)

    def match(self, a, b):
        import torch
        from PIL import Image
        with torch.inference_mode():
            if self.name == 'roma':
                warp, certainty = self.model.match(Image.fromarray(a), Image.fromarray(b), device=self.device)
                if warp.ndim == 3:
                    warp, certainty = warp[None], certainty[None]
                w = warp.shape[2] // 2
                return warp[:, :, :w, 2:], warp[:, :, w:, :2], certainty[:, :, :w, None], certainty[:, :, w:, None]
            result = self.model.match(Image.fromarray(a), Image.fromarray(b))
            return result['warp_AB'], result['warp_BA'], result['overlap_AB'], result['overlap_BA']


def online_track(model, video, query_rc, device='cuda'):
    """Replay completed clip using overlapping online windows, without artificial frames."""
    import torch
    tensor = torch.from_numpy(video).to(device).float().permute(0, 3, 1, 2)[None]
    queries = np.column_stack([np.zeros(len(query_rc)), query_rc[:, ::-1]])
    query = torch.as_tensor(queries, device=device, dtype=torch.float32)[None]
    with torch.inference_mode():
        model(tensor[:, :1], is_first_step=True, queries=query, add_support_grid=True)
        # Each call extends the prefix by step; final partial window flushes the tail.
        for start in range(0, max(1, len(video) - model.step), model.step):
            tracks, vis = model(tensor[:, start:start + 2 * model.step], is_first_step=False,
                                add_support_grid=True)
    if tracks.shape[1] < len(video):
        raise RuntimeError('Online tracker did not cover complete clip')
    return tracks[0, :len(video)].cpu().numpy(), vis[0, :len(video)].cpu().numpy()
