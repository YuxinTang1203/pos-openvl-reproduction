"""Keep the pixel selected by a policy attached to its contact command."""

from collections import deque

import numpy as np


class PixelParts:
    def __init__(self):
        self.entries = deque(maxlen=8)
        self.sequence = 0

    def record(self, point, step):
        xyz = np.asarray(point.xyz, dtype=float)
        if point.surface != "object" or xyz.shape != (3,) or not np.isfinite(xyz).all():
            return None
        self.sequence += 1
        ref = dict(
            target=f"pixel-{self.sequence}",
            camera=point.camera,
            views=getattr(point, "views", None),
            height_guess=getattr(point, "height_guess", False),
            pixel_rc=list(point.pixel),
            step=step,
            xyz_m=xyz.tolist(),
            top_z_m=float(xyz[2]),
        )
        self.entries.appendleft((point, ref))
        return ref

    def resolve(self, goal, explicit=None):
        if explicit is not None:
            for point, ref in self.entries:
                if explicit is point:
                    return ref, "explicit"
            raise ValueError("part must be a retained object point returned by back_project")
        # Policies often copy XY into a list and independently set approach depth.
        # Match the returned coordinate precision, not the nearest scene object.
        matches = [
            ref
            for _, ref in self.entries
            if np.allclose(goal[:2], ref["xyz_m"][:2], atol=0.00005, rtol=0)
        ]
        if len(matches) == 1:
            return matches[0], "copied_xy"
        return None, "ambiguous" if matches else "unlinked"
