"""RGB feature measurements for the orange-capped tube and blue hole rack."""
from __future__ import annotations

import numpy as np

from .phase_geometry import triangulate_point


def locate_end_face(rgb, mask, *, distal_pixel=None):
    """Find the narrow grey end of the white tube with an orange cap."""
    import cv2

    _, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if len(stats) < 2:
        raise ValueError("Empty SAM3 mask")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    tube = components == largest
    rows, cols = np.nonzero(tube)
    pixels = np.column_stack((rows, cols))
    centre = pixels.mean(axis=0)
    _, singular, axes = np.linalg.svd(pixels - centre, full_matrices=False)
    if len(singular) < 2 or singular[1] == 0 or singular[0] / singular[1] < 1.5:
        raise ValueError("SAM3 component is not elongated")
    axis = axes[0]
    rgb_tube = rgb[rows, cols].astype(int)
    red, green, blue = rgb_tube.T
    orange = (red - blue > 35) & (red - green > 8)
    if distal_pixel is None:
        if orange.sum() < 0.02 * len(pixels):
            raise ValueError("Cannot identify the capped end")
        cap_direction = (pixels[orange].mean(axis=0) - centre) @ axis
        if cap_direction > 0:
            axis = -axis
    else:
        # Fingers often hide the cap of a held tube. The projected gripper
        # and tip hint determine the distal direction in that case.
        axis_agreement = float(axis @ distal_pixel)
        if abs(axis_agreement) < 0.75:
            raise ValueError("SAM3 component does not follow the expected tube axis")
        if axis_agreement < 0:
            axis = -axis
    axial = (pixels - centre) @ axis
    length = float(np.ptp(axial))
    if distal_pixel is None and abs(cap_direction) < 0.2 * length:
        raise ValueError("Cap colour does not pick out a tube end")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    neutral = np.ptp(rgb, axis=2) < (20 if distal_pixel is None else 38)
    distance = axial.max() - axial
    # Pixels nearest the projected tip carry more weight than the adjacent
    # white, lit wall. Smooth the histogram to avoid quantization peaks.
    tip_pixels = (distance < 0.12 * length) & neutral[rows, cols]
    if tip_pixels.sum() < 12:
        raise ValueError("Insufficient neutral pixels near the narrow end")
    histogram = np.bincount(
        gray[rows[tip_pixels], cols[tip_pixels]],
        weights=np.exp(-distance[tip_pixels] / (0.025 * length)),
        minlength=256,
    )
    face_level = int(np.argmax(np.convolve(histogram, np.ones(7), mode="same")))
    yy, xx = np.ogrid[:tube.shape[0], :tube.shape[1]]
    distal = axial.max() - ((yy - centre[0]) * axis[0] + (xx - centre[1]) * axis[1])
    if distal_pixel is None:
        face_pixels = tube & neutral & (distal < 0.17 * length) & (abs(gray.astype(int) - face_level) <= 7)
        cleaned = cv2.morphologyEx(
            face_pixels.astype("uint8"), cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
    else:
        # Exclude the lighter tube wall and taper. The held face can pick
        # up colour from the table, and can be only a few pixels thick.
        wall_level = np.percentile(gray[rows[tip_pixels], cols[tip_pixels]], 80)
        face_pixels = tube & neutral & (distal < 0.10 * length) & (gray < 0.80 * wall_level)
        cleaned = face_pixels.astype("uint8")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
    if len(stats) < 2:
        raise ValueError("No connected end face")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    face = (labels == largest).astype("uint8")
    contours, _ = cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 10:
        raise ValueError("Insufficient end face contour support")
    centre_xy, diameters, _ = cv2.fitEllipse(contour)
    if min(diameters) < (3 if distal_pixel is None else 1.5) or max(diameters) > 0.3 * length:
        raise ValueError("Implausible end face ellipse")
    return np.array(centre_xy[::-1]), contour[:, 0, ::-1], {
        "face_gray_level": face_level,
        "face_area_px": int(face.sum()),
        "ellipse_diameters_px": list(diameters),
    }


def hint_pixel(view, hint):
    row, col, depth = view.project(hint[None, :])
    if depth[0] <= 0:
        raise ValueError("Feature hint lies behind the camera")
    return np.array([row[0], col[0]]), float(depth[0])


def tube_tip(rgb, view, hint, candidates, *, grasp_xyz=None):
    """Select the SAM3 instance whose visible tip is closest to the coarse hint."""
    pixel, depth = hint_pixel(view, hint)
    distal = None
    if grasp_xyz is not None:
        grasp_pixel, _ = hint_pixel(view, grasp_xyz)
        distal = pixel - grasp_pixel
        if np.linalg.norm(distal) < 6:
            raise ValueError("Tube axis is foreshortened in this view")
        distal /= np.linalg.norm(distal)
    choices = []
    for candidate in candidates:
        mask = np.asarray(candidate.mask, dtype=bool)
        if mask.shape != view.shape:
            continue
        if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            continue
        try:
            centre, _, _ = locate_end_face(rgb, mask, distal_pixel=distal)
        except ValueError:
            continue
        error = np.linalg.norm(centre - pixel) * depth / min(view.fx, view.fy)
        if error <= (0.06 if distal is None else 0.035):
            choices.append((float(error), centre))
    choices.sort(key=lambda item: item[0])
    if not choices or any(
        error - choices[0][0] < 0.01 and np.linalg.norm(centre - choices[0][1]) > 3
        for error, centre in choices[1:]
    ):
        raise ValueError("Tube tip missing or ambiguous near the hint")
    return choices[0][1]


def rack_openings(rgb, view, hint, *, search_radius_m):
    """Detect closed circular rims on the blue rack around a world hint."""
    import cv2

    pixel, depth = hint_pixel(view, hint)
    reach = int(np.ceil(view.fx * search_radius_m / depth))
    start = np.maximum(0, np.floor(pixel).astype(int) - reach)
    end = np.minimum(view.shape, np.ceil(pixel).astype(int) + reach + 1)
    if np.any(end - start < 8):
        raise ValueError("Rack hint lies outside the view")
    patch = rgb[start[0]:end[0], start[1]:end[1]].astype(int)
    red, green, blue = patch.transpose(2, 0, 1)
    top_face = (green >= 155) & (green > red + 14) & (blue > red + 22)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (~top_face).astype("uint8"), connectivity=4
    )
    height, width = labels.shape
    choices = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < 12 or x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        # Rectify to the hint plane. The reprojected circle centre is
        # independent of its height, provided the physical rim is horizontal.
        mask = (labels[y:y+h, x:x+w] == index).astype("uint8")
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pixels = contours[0][:, 0, ::-1] + start + [y, x]
        xy, forward = view.on_plane(*pixels.T, float(hint[2]))
        if len(xy) < 8 or not forward.all():
            continue
        xy_mean = xy.mean(axis=0)
        centred = xy - xy_mean
        squared = (centred**2).sum(axis=1)
        solution, _, rank, _ = np.linalg.lstsq(
            np.column_stack((2 * centred, np.ones(len(centred)))), squared, rcond=None
        )
        if rank != 3:
            continue
        radius_samples = np.linalg.norm(centred - solution[:2], axis=1)
        radius = float(np.median(radius_samples))
        fit_error = np.sqrt(np.mean((radius_samples - radius)**2))
        if not 0.009 <= radius <= 0.021 or fit_error > 0.2 * radius:
            continue
        row, col, _ = view.project(np.array([[*(xy_mean + solution[:2]), hint[2]]]))
        centre = np.array([row[0], col[0]])
        error = np.linalg.norm(centre - pixel) * depth / min(view.fx, view.fy)
        if error <= search_radius_m:
            choices.append((float(error), centre))
    return choices


def slot_centre(rgb, view, hint):
    """Locate an open circular slot near a rough rack point in the original RGB."""
    choices = rack_openings(rgb, view, hint, search_radius_m=.065)
    choices = [(error, centre) for error, centre in choices if error <= .035]
    choices.sort(key=lambda item: item[0])
    if not choices or (len(choices) > 1 and choices[1][0] - choices[0][0] < 0.004):
        raise ValueError("Open slot missing or ambiguous near the hint")
    return choices[0][1]


def measure_feature(views, pixels, hint, *, max_offset_m):
    """Fit the same physical point and reject estimates far from its coarse target."""
    fit = triangulate_point(views, pixels, max_reprojection_px=2.0)
    if fit["status"] != "ok":
        return fit
    if np.linalg.norm(np.asarray(fit["xyz_m"]) - hint) > max_offset_m:
        return {**fit, "status": "unknown", "reason": "feature_outside_hint_region", "xyz_m": None}
    return fit
