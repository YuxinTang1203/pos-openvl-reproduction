"""Reattach registered current camera pixels within the existing image budget."""


def select_camera_images(evidence, image_bytes, pending, motion_epoch, limit):
    """Keep the latest original per camera, then fill with pending images.

    This changes delivery only. It never changes source time, eligibility,
    inspection state, or claims; the caller still performs its original audit.
    """
    if limit <= 0:
        return []
    latest = {}
    for ref, item in evidence.items():
        source = item.get('openvl_source') or {}
        camera = source.get('camera')
        if (ref in image_bytes and item.get('type') == 'image'
                and item.get('motion_epoch') == motion_epoch
                and item.get('current_eligible') is True
                and source.get('current_camera_pixels') is True
                and source.get('is_original_camera_frame') is True and camera):
            latest[camera] = ref
    # New observations keep priority. Retained cameras can fill slots otherwise
    # occupied by duplicate views of the same camera in the recent packet.
    order = list(evidence)
    refs = sorted(latest.values(), key=lambda ref: order.index(ref), reverse=True)[:limit]
    for ref in reversed(pending):
        if len(refs) == limit:
            break
        if ref in image_bytes and ref not in refs:
            refs.append(ref)
    return [(ref, image_bytes[ref]) for ref in reversed(refs)]
