"""Bounded robot pose correction from a held point and a destination point."""
import numpy as np

from .hosts import robodojo_kinematics as kin


def feature_goal(hand, held_xyz, destination_xyz, *, direction, clearance, held_axis=None,
                 max_shift=.065, max_turn_deg=12.):
    """Place the observed held feature at a signed distance from a fixed feature."""
    held = np.asarray(held_xyz, dtype=float)
    destination = np.asarray(destination_xyz, dtype=float)
    axis = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(axis)
    if (any(value.shape != (3,) or not np.isfinite(value).all() for value in (held, destination, axis))
            or not np.isfinite([clearance, max_shift, max_turn_deg]).all() or norm <= 1e-9
            or max_shift <= 0 or not 0 < max_turn_deg <= 180):
        raise ValueError("Expected finite XYZ points and a nonzero approach direction")
    axis = axis / norm
    rotation = kin.rot_from_quat(hand.eef_quat)
    offset = rotation.T @ (held - hand.tcp_pos)
    adjusted = rotation
    if held_axis is not None:
        seen = np.asarray(held_axis, dtype=float)
        if seen.shape != (3,) or not np.isfinite(seen).all() or np.linalg.norm(seen) <= 1e-9:
            raise ValueError("Expected a finite nonzero feature axis")
        seen = seen / np.linalg.norm(seen)
        cross = np.cross(seen, axis)
        sine = np.linalg.norm(cross)
        cosine = float(np.clip(seen @ axis, -1, 1))
        if sine > 1e-8 or cosine < 0:
            angle = min(np.arctan2(sine, cosine), np.deg2rad(max_turn_deg))
            if sine <= 1e-8:
                cross = np.cross(seen, np.eye(3)[np.argmin(np.abs(seen))])
            x, y, z = cross / np.linalg.norm(cross)
            skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
            adjusted = (np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew) @ rotation
    goal = destination + axis * clearance - adjusted @ offset
    if np.linalg.norm(goal - hand.tcp_pos) > max_shift:
        return None
    return goal.tolist(), kin.angles(adjusted)
