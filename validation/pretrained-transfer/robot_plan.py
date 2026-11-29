"""A shared reachability check for a target contact followed by approach and lift."""

import numpy as np
from pyrualean.hosts import robodojo_kinematics as kin


def plan(candidates, joints, surface=None, *, approach_m=.065, lift_m=.12):
    checked = 0
    for item in candidates:
        xyz = np.asarray(item["xyz"])
        original = np.asarray(item["rot"])
        for arm in sorted(
            joints, key=lambda a: np.linalg.norm(kin.tcp(kin.fk(a, joints[a])) - xyz)
        ):
            for sign in (1, -1):
                rot = original @ np.diag([1, sign, sign])
                if surface is not None and not clear_open_fingers(xyz, rot, surface):
                    continue
                t = np.eye(4)
                t[:3, :3] = rot
                pre = xyz - approach_m * rot[:, 0]
                if min(xyz[2], pre[2]) < kin.TABLE_Z + 0.002:
                    continue
                checked += 1
                q = joints[arm]
                ok = True
                for pos in (pre, xyz, xyz + [0, 0, lift_m]):
                    t[:3, 3] = pos
                    ik = kin.solve(arm, t, q, iterations=55)
                    if not ik.ok or ik.collides:
                        ok = False
                        break
                    q = ik.q
                if ok:
                    return dict(
                        arm=arm,
                        xyz=xyz.tolist(),
                        pre=pre.tolist(),
                        angles=kin.angles(rot),
                        checked=checked,
                        score=item.get("score"),
                    )
    return None


def centered(xyz, yaw):
    return [
        dict(xyz=xyz, rot=kin.orientation(p, yaw + dy, 0))
        for p in (90, 78, 66, 54, 42)
        for dy in (0, 90, -45, 45)
    ]


def clear_open_fingers(xyz, rot, surface):
    """Check the open pads at contact and along the approach against the observed target."""
    from itertools import product
    from pyrualean.hosts import robodojo_sight as sight

    low, high = np.asarray(sight.OWN_FINGER_X_M) - kin.TCP_OFFSET
    inner = sight.OWN_FINGER_INNER_M
    outer = inner + sight.OWN_FINGER_THICK_M
    z0, z1 = sight.OWN_FINGER_Z_M
    corners = np.asarray(list(product((low, high), (-outer, outer), (z0, z1))))
    if np.min((corners @ rot.T)[:, 2] + xyz[2]) < kin.TABLE_Z:
        return False
    x, y, z = ((surface - xyz) @ rot).T
    band = (x >= low - 0.065) & (x <= high) & (z >= z0) & (z <= z1)
    return not np.any(band & (abs(y) >= inner) & (abs(y) <= outer))


def native_grasp_plan(candidates, joints, home, *, approach_m=.06, lift_m=.10):
    """Select a model pose with native approach, closing and lift paths."""
    from pyrualean.hosts.robodojo_tools import _plan

    for item in candidates[:24]:
        xyz, rotation = np.asarray(item["xyz"]), np.asarray(item["rot"])
        if not clear_open_fingers(xyz, rotation, np.empty((0, 3))):
            continue
        arms=sorted(joints,key=lambda a:np.linalg.norm(kin.tcp(kin.fk(a,joints[a]))-xyz))
        for arm in arms:
            q=joints[arm]
            hover=xyz-approach_m*rotation[:,0]
            path=[]
            for target,route in ((hover,"auto"),(xyz,"line"),(xyz+[0,0,lift_m],"line")):
                mat=np.eye(4)
                mat[:3,:3],mat[:3,3]=rotation,target
                way,_,error,note=_plan(arm,q,mat,route,home)
                if error or note or not way:
                    break
                q=way[-1]
                path.append(target.tolist())
            if len(path)==3:
                return arm,item,path
    return None
