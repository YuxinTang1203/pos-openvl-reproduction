"""Point at a handle only within a crop locked to one detected mug."""
from io import BytesIO
from math import isfinite

import cv2
import numpy as np
from PIL import Image


def distinct_mugs(masks):
    kept = []
    for mask in sorted(masks, key=np.count_nonzero, reverse=True):
        area = np.count_nonzero(mask)
        if not area:
            continue
        y, x = np.nonzero(mask)
        redundant = False
        for other in kept:
            oy, ox = np.nonzero(other)
            contained = (x.min() >= ox.min() and x.max() <= ox.max() and
                         y.min() >= oy.min() and y.max() <= oy.max())
            if np.count_nonzero(mask & other) >= .8*area or (contained and area < .2*len(ox)):
                redundant = True
                break
        if not redundant:
            kept.append(mask)
    return sorted(kept, key=lambda m: np.median(np.nonzero(m)[1]))


def point_in_crop(image, mask, ask):
    y, x = np.nonzero(mask)
    box = (max(0, int(x.min())-8), max(0, int(y.min())-8),
           min(image.width, int(x.max())+9), min(image.height, int(y.max())+9))
    crop = image.crop(box)
    buf = BytesIO()
    crop.resize((crop.width*5, crop.height*5), Image.Resampling.BICUBIC).save(buf, format="PNG")
    raw = ask(buf.getvalue(), "The crop is centered on one selected mug. Locate its handle. "
              "Point at the center of the visible handle region, including its loop. "
              "If the handle cannot be distinguished from the body or gripper, use null; do not guess. "
              'Return JSON {"handle":[x,y]} or {"handle":null}. Coordinates 0..1000 in this crop.')
    p = raw.get("points", raw)
    p = p.get("handle") if isinstance(p, dict) else None
    result = dict(box=box, raw=raw, xy=None, status="unresolved")
    if isinstance(p,list) and len(p)==2 and all(type(v) in (int,float) and isfinite(v) and 0<=v<=1000 for v in p):
        xy = [box[0]+crop.width*p[0]/1000,box[1]+crop.height*p[1]/1000]
        support = cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8))
        col,row=np.rint(xy).astype(int)
        if 0<=row<image.height and 0<=col<image.width and support[row,col]:
            result.update(xy=xy,status="returned")
        else:
            result.update(status="outside_locked_instance")
    return result


def handle_region(image, cup, segmenter):
    """Segment the visible handle independently of the vision model's point."""
    y, x = np.nonzero(cup)
    top, left = max(0, int(y.min())-8), max(0, int(x.min())-8)
    region = np.s_[top:y.max()+9, left:x.max()+9]
    crop = np.asarray(image)[region]
    zoom = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    support = cv2.dilate(cup[region].astype(np.uint8), np.ones((7, 7), np.uint8))
    best, score = None, -1
    for candidate in segmenter.segment_all(zoom, text_prompt="mug handle", min_score=.2):
        if not candidate.found:
            continue
        mask = cv2.resize(candidate.mask.astype(np.float32), (crop.shape[1], crop.shape[0]),
                          interpolation=cv2.INTER_AREA) >= .5
        area = mask.sum()
        if 0 < area <= .5*cup.sum() and (mask & support.astype(bool)).sum() >= .85*area:
            if candidate.score > score:
                best, score = mask, candidate.score
    material = np.zeros_like(cup, dtype=np.uint8)
    if best is not None:
        material[region] = best.astype(np.uint8)*255
    # The original task asks for the handle region, including its enclosed opening.
    contours, _ = cv2.findContours(material, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = cv2.drawContours(np.zeros_like(material), contours, -1, 255, cv2.FILLED)
    return material, outline


def point_on_handle(xy, outline):
    if xy is None:
        return False
    x,y = np.rint(xy).astype(int)
    return 0 <= x < outline.shape[1] and 0 <= y < outline.shape[0] and bool(outline[y,x])
