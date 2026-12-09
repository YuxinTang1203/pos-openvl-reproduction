"""Official pretrained RoMa/DINOv2 correspondences in calibrated image pixels.

No object category, plane, simulator state or inferred hidden surface is used.
The neural network and weights are the upstream implementation; this adapter
only handles crops, coordinates, instance support and measured geometry.
"""
from pathlib import Path

import numpy as np
import cv2

from .visible_correspondence import VisibleMatcher, contains, unknown
from .phase_geometry import triangulate_point


def normalized(xy, shape):
    return (np.asarray(xy) + .5) / np.asarray(shape[::-1]) * 2 - 1


def pixels(xy, shape):
    return (np.asarray(xy) + 1) * np.asarray(shape[::-1]) / 2 - .5


def rotate_pixels(rc, shape, turns):
    """Original row/column coordinates after numpy.rot90, without interpolation."""
    rc = np.asarray(rc)
    r, c = rc[...,0], rc[...,1]
    h, w = shape[:2]
    return np.stack(((r,c),(w-1-c,r),(h-1-r,w-1-c),(c,h-1-r))[turns%4],axis=-1)


def alignment_turns(source, target):
    # Source camera +x expressed in target image coordinates (+row is -y).
    horizontal = source.rot[:,0]
    angle = np.arctan2(-np.dot(horizontal,target.rot[:,1]),np.dot(horizontal,target.rot[:,0]))
    return int(np.rint(angle/(np.pi/2)))%4


def sample_field(field, xy):
    import torch
    import torch.nn.functional as F
    if field.ndim == 2:
        field = field[..., None]
    if field.ndim == 3:
        field = field[None]
    query = torch.as_tensor(np.asarray(xy).copy(), device=field.device, dtype=field.dtype)[None, None]
    return F.grid_sample(field.permute(0, 3, 1, 2), query, align_corners=False,
                         padding_mode='border')[0, :, 0].T.float().cpu().numpy()


def region(image, mask, cropped):
    if not cropped:
        return image, np.zeros(2, int)
    points = np.argwhere(mask)
    low, high = points.min(0), points.max(0) + 1
    padding = np.maximum(8, (high-low)//4)
    low, high = np.maximum(0, low-padding), np.minimum(image.shape[:2], high+padding)
    return image[low[0]:high[0], low[1]:high[1]], low


def sample_correspondences(pair, seeds):
    ab, ba, ca, cb = pair['fields']
    seeds = np.asarray(seeds).reshape(-1, 2)
    qa = normalized((seeds-pair['offsets'][0])[:, ::-1], pair['shapes'][0])
    qb = sample_field(ab, qa)
    inside = np.isfinite(qb).all(axis=1) & (np.abs(qb) <= 1).all(axis=1)
    safe_qb = np.where(inside[:, None], qb, 0.)
    back = sample_field(ba, safe_qb)
    confidence = np.minimum(sample_field(ca, qa)[:, 0], sample_field(cb, safe_qb)[:, 0])
    target = pixels(qb, pair['shapes'][1])[:, ::-1]
    target = rotate_pixels(target,pair['shapes'][1],-pair.get('target_turns',0)) + pair['offsets'][1]
    reverse = pixels(back, pair['shapes'][0])[:, ::-1] + pair['offsets'][0]
    cycle = np.linalg.norm(reverse-seeds, axis=1)
    return target, confidence, cycle, inside


class RoMaMatcher(VisibleMatcher):
    max_queries = 64

    def __init__(self, *, device='cuda', cropped=False, model=None, align_roll=False, cached_weights_only=False):
        super().__init__(None)
        self.device, self.cropped, self.model = device, cropped, model
        self.align_roll = align_roll
        self.cached_weights_only = cached_weights_only

    def fields(self, images):
        import torch
        from PIL import Image
        # SAM3 can change this process-wide setting. The official RoMa model
        # requires full float32 matmul; restore its caller's setting afterwards.
        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('highest')
        try:
            # SAM3's interactive predictor may leave an outer BF16 autocast
            # context active. RoMa controls mixed precision inside its network.
            with torch.autocast(torch.device(self.device).type, enabled=False), torch.inference_mode():
                if self.model is None:
                    from romatch import roma_indoor
                    options = {}
                    if self.cached_weights_only:
                        cache = Path(torch.hub.get_dir()) / 'checkpoints'
                        checkpoint = cache / 'roma_indoor.pth'
                        backbone = cache / 'dinov2_vitl14_pretrain.pth'
                        if not checkpoint.is_file() or not backbone.is_file():
                            raise FileNotFoundError('GAPH requires the existing RoMa v1 and backbone weights in TORCH_HOME')
                        options.update(weights=torch.load(checkpoint, map_location='cpu', weights_only=True),
                                       dinov2_weights=torch.load(backbone, map_location='cpu', weights_only=True))
                    self.model = roma_indoor(device=self.device, use_custom_corr=False, do_compile=False, **options)
                warp, certainty = self.model.match(*[Image.fromarray(im) for im in images], device=self.device)
        finally:
            torch.set_float32_matmul_precision(previous_precision)
        if warp.ndim == 3:
            warp, certainty = warp[None], certainty[None]
        width = warp.shape[2] // 2
        return tuple(v.detach().cpu() for v in (
            warp[:, :, :width, 2:], warp[:, :, width:, :2],
            certainty[:, :, :width, None], certainty[:, :, width:, None]))

    def _prepare_pair(self, views, images, masks):
        if any(not np.any(mask) for mask in masks):
            return unknown('no_associated_instance')
        turns = alignment_turns(*views) if self.align_roll else 0
        # With a large image rotation, compare contextual object crops rather
        # than a rotated rectangular scene with unrelated border content.
        cropped = self.cropped if self.cropped is not None else turns != 0
        crops, offsets = zip(*(region(im, mask, cropped) for im, mask in zip(images, masks)))
        crops = [crops[0],np.ascontiguousarray(np.rot90(crops[1],turns))]
        return dict(status='ok', fields=self.fields(crops), offsets=offsets,
                    shapes=[im.shape[:2] for im in crops],target_turns=turns,cropped=cropped)

    def propose(self, views, images, masks, seed):
        pair = self.prepare_pair(views, images, masks)
        if pair['status'] != 'ok':
            return pair
        targets, confidences, cycles, inside = sample_correspondences(pair, [seed])
        if not inside[0]:
            return unknown('match_outside_image')
        target, confidence, cycle = targets[0], float(confidences[0]), float(cycles[0])
        details = dict(source_rc=np.asarray(seed).tolist(), target_rc=target.tolist(),
                       confidence=confidence, roundtrip_px=cycle,
                       target_alignment_degrees=90*pair.get('target_turns',0),context_crop=pair.get('cropped',False))
        if not np.isfinite([confidence, cycle]).all():
            return unknown('invalid_match', **details)
        if confidence < .2:
            return unknown('weak_match', **details)
        if cycle > 4.:
            return unknown('roundtrip_conflict', **details)
        if not contains(masks[1], [target])[0]:
            return unknown('outside_associated_instance', **details)
        return dict(status='matched', **details)

    def support_seeds(self, views, images, masks):
        pair = self.prepare_pair(views, images, masks)
        if pair['status'] != 'ok':
            return []
        if 'support_seeds' not in pair:
            # Use the pretrained matcher's own confident material, with spatial
            # separation, rather than spend every query on untextured pixels.
            confidence = pair['fields'][2][0, ::4, ::4, 0].numpy()
            h, w = pair['fields'][2].shape[1:3]
            rr, cc = np.mgrid[:h:4, :w:4]
            rc = (np.c_[rr.ravel()+.5, cc.ravel()+.5] / [h,w]
                  * pair['shapes'][0] - .5 + pair['offsets'][0])
            inner = cv2.erode(np.asarray(masks[0], np.uint8), np.ones((3,3), np.uint8)).astype(bool)
            valid = contains(inner, rc) & (confidence.ravel() >= .2)
            candidates = np.flatnonzero(valid)
            if not len(candidates):
                pair['support_seeds'] = []
                return []
            targets, scores, cycles, inside = sample_correspondences(pair, rc[candidates])
            valid = inside & (scores >= .2) & (cycles <= 4.) & contains(masks[1], targets)
            candidates, scores = candidates[valid], scores[valid]
            candidates = candidates[np.argsort(-scores, kind='stable')]
            selected, nearest = [], np.full(len(candidates), np.inf)
            for _ in range(min(64, len(candidates))):
                index = 0 if not selected else int(nearest.argmax())
                if selected and nearest[index] < 4.:
                    break
                point = rc[candidates[index]]
                selected.append(point.tolist())
                nearest = np.minimum(nearest, np.linalg.norm(rc[candidates]-point, axis=1))
            pair['support_seeds'] = selected
        return pair['support_seeds']

    def match(self, views, images, masks, seed):
        if len(views) != 2 or len(images) != 2 or len(masks) != 2:
            raise ValueError('Two calibrated images and associated masks required')
        if any(np.shape(mask) != tuple(view.shape) or image.shape != (*view.shape, 3)
               for view, image, mask in zip(views, images, masks)):
            raise ValueError('RGB, mask and calibration sizes differ')
        if not contains(masks[0], [seed])[0]:
            return unknown('source_not_visible_material')
        proposal = self.propose(views, images, masks, seed)
        if proposal['status'] != 'matched':
            return proposal
        fit = triangulate_point(views, [seed, proposal['target_rc']], pixel_sigma_px=2.,
            min_ray_angle_deg=5., max_reprojection_px=4., max_std_m=.020)
        return {**proposal, **fit, 'method': 'roma_dinov2_visible_correspondence',
                'geometry_kind': 'point', 'observability': 'visible',
                'semantic_status': 'proposal', 'actionable': fit['status'] == 'ok',
                'correspondence_check': 'bidirectional', 'sigma_m': max(fit.get('std_xyz_m', [.008]))}
