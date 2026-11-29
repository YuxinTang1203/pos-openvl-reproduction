"""RGB-only identity check, calibrated stereo, and wrist-view planning."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from pyrualean.hosts import robodojo_kinematics as kin, robodojo_sight as sight
from pyrualean.openvl_geometry import calibrated_view


def rough_target(head, rc):
    # Table height plus a generic half-object height, only for aiming.
    xy, ok = head.on_plane(*rc, kin.TABLE_Z + .045)
    if not ok:
        raise ValueError("Head ray does not reach tabletop")
    return np.r_[xy, kin.TABLE_Z + .045]


def measure(metas, images, centers, parts):
    views = list(map(calibrated_view, metas))
    if any(p is None for p in centers):
        return {"status": "missing_instance"}
    anchor = rough_target(views[0], centers[0])
    # Bound possible wrist sightings by the selected instance's tabletop region.
    # The two independently predicted centres need not be the same surface point.
    ray = views[1].rays(*centers[1])
    delta = anchor - views[1].pos
    along = np.dot(delta, ray) / np.dot(ray, ray)
    gap = np.linalg.norm(delta - along * ray)
    if along <= 0 or gap > .075:
        return {"status": "inconsistent_instance", "ray_gap_m": float(gap)}
    if any(p is None for p in parts):
        return {"status": "missing_part", "ray_gap_m": float(gap)}
    from pyrualean.part_geometry import stereo_point
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
    xyz, status = stereo_point(metas, views, gray, *parts)
    if xyz is not None and np.linalg.norm(xyz-anchor) > .11:
        xyz, status = None, "outside_target_region"
    return {"status": status, "ray_gap_m": float(gap),
            "xyz_m": xyz.tolist() if xyz is not None else None}


def plan(head_meta, head_rc, initial):
    target = rough_target(calibrated_view(head_meta), head_rc)
    initial = np.asarray(initial)
    limits = np.asarray(kin.JOINT_LIMITS)
    def residual(q):
        pose = kin.fk("right", q)
        wrist = sight.wrist_view([*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])])
        local = (target - wrist.pos) @ wrist.rot
        tcp = kin.tcp(pose)
        return np.r_[local[0], local[1], .5*(local[2]+.36),
                     2*max(0, kin.TABLE_Z+.19-tcp[2]), .014*(q-initial)]
    start = np.clip(initial + [0, .45, .35, 0, 0, 0], limits[:,0], limits[:,1])
    return least_squares(residual, start, bounds=(limits[:,0], limits[:,1])).x


if __name__ == "__main__":
    import sys, json
    from PIL import Image
    payload = json.load(sys.stdin)
    result = measure(payload["metas"], [np.asarray(Image.open(f)) for f in payload["files"]],
                     payload["centers"], payload["parts"])
    print(json.dumps(result))
