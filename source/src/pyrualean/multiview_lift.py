"""Multiview target displacement from synchronized RGB frames and joint encoders."""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
ROOT = Path(__file__).resolve().parents[3]
MODELS = Path(os.environ.get("PYRUA_PRETRAINED_MODELS", ROOT / "assets/pretrained-transfer"))


def views(joints):
    out = [sight.head_view()]
    for arm in ("left", "right"):
        t = kin.fk(arm, joints[arm])
        out.append(sight.wrist_view([*t[:3, 3], *kin.quat_wxyz(t[:3, :3])]))
    return out


def matrices(v):
    return (
        np.array([[v.fx, 0, v.cx], [0, v.fy, v.cy], [0, 0, 1]], np.float32),
        (v.pose @ np.diag([1, -1, -1, 1])).astype(np.float32),
    )


def triangulate(uv, cameras, visible):
    origins = []
    rays = []
    for xy, v, ok in zip(uv, cameras, visible):
        if not ok or not (0 <= xy[0] < v.shape[1] and 0 <= xy[1] < v.shape[0]):
            continue
        vec = v.rays(xy[1], xy[0])
        rays.append(vec / np.linalg.norm(vec))
        origins.append(v.pos)
    if len(rays) < 2:
        return None
    a = np.eye(3)[None, :, :] - np.asarray(rays)[:, :, None] * np.asarray(rays)[:, None, :]
    if np.linalg.cond(a.sum(0)) > 1e4:
        return None
    return np.linalg.solve(a.sum(0), (a @ np.array(origins)[:, :, None]).sum(0)).ravel()


def predict(model, rgb, joints, times, seed, device):
    import torch

    h, w = 288, 384
    pts = np.asarray(seed) + np.array(
        [[0, 0, 0], [0.003, 0, 0], [-0.003, 0, 0], [0, 0.003, 0], [0, -0.003, 0]]
    )
    cams = [views(joints[t]) for t in times]
    keep = []
    query = []
    for i, v in enumerate(cams[0]):
        r, c, d = v.project(pts)
        if np.all((d > 0) & (r >= 0) & (r < 480) & (c >= 0) & (c < 640)):
            keep.append(i)
            query.append(np.stack([np.zeros_like(r), c * w / 640, r * h / 480], axis=-1))
    if len(keep) < 2:
        return dict(reason="query outside second camera")
    rgb = rgb[keep]
    k = []
    e = []
    for i in keep:
        pair = [matrices(t[i]) for t in cams]
        k.append([np.diag([w / 640, h / 480, 1]) @ m[0] for m in pair])
        e.append([np.linalg.inv(m[1]) for m in pair])

    def tensor(x):
        return torch.as_tensor(np.array(x), device=device, dtype=torch.float32)[None]

    with torch.inference_mode():
        xy, vis, conf, _ = model(
            tensor(rgb).permute(0, 1, 2, 5, 3, 4),
            tensor(query),
            tensor(k),
            tensor(e),
            fmaps_chunk_size=4,
        )
    xy = xy[0].cpu().numpy() * np.array([640 / w, 480 / h])
    vis = vis[0].cpu().numpy()
    path = []
    for j, cs in enumerate(cams):
        estimates = [
            triangulate(xy[:, j, p], [cs[i] for i in keep], vis[:, j, p] > 0.5)
            for p in range(len(pts))
        ]
        delta = [v - pts[i] for i, v in enumerate(estimates) if v is not None]
        path.append(np.median(delta, axis=0).tolist() if delta else None)
    return dict(times=times, displacement_m=path, views=keep)


def load_model(repo, weights, device):
    import torch

    sys.path.insert(0, str(repo.resolve()))
    from models.mvtap import MVTAP

    model = MVTAP(view_att=True, use_cam_embed=True, bilinear_mode="border", use_checkpoint=False)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(
        {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}
        if any(k.startswith("model.") for k in state)
        else state
    )
    model.to(device).eval()
    return model


class LiftEvidence:
    def __init__(self, seed):
        self.seed = np.asarray(seed, dtype=float)
        self.frames = []
        self.joints = []
        self.endpoint_available = False

    @classmethod
    def begin(cls, primitives, seed):
        if os.environ.get("PYRUA_MULTIVIEW_LIFT", "1") == "0":
            return None
        if (
            not (MODELS / "mv-complete.ckpt").is_file()
            or not (MODELS / "MV-TAP/models/mvtap.py").is_file()
        ):
            return None
        if not callable(getattr(getattr(primitives, "env", None), "get_obs", None)):
            return None
        clip = cls(seed)
        clip.append(tools._obs(primitives))
        return clip if clip.endpoint_available else None

    def append(self, obs):
        self.endpoint_available = False
        state = tools._shown(obs)
        if not all(side + "_arm_joint_state" in state for side in ("left", "right")):
            return
        colors = [obs.get("vision", {}).get(cam, {}).get("color") for cam in CAMERAS]
        if any(color is None or color.shape[:2] != (480, 640) for color in colors):
            return
        # Keep the reference frame and bound memory for unexpectedly long motion paths.
        if len(self.frames) >= 64:
            self.frames = self.frames[::2]
            self.joints = self.joints[::2]
        self.frames.append(
            [
                cv2.resize(color[..., :3], (384, 288), interpolation=cv2.INTER_AREA)
                for color in colors
            ]
        )
        self.joints.append([tools._joints(state, side) for side in ("left", "right")])
        self.endpoint_available = True

    def verify(self, tcp_delta):
        if not self.endpoint_available or len(self.frames) < 2 or tcp_delta[2] < 0.05:
            return None
        ids = np.linspace(0, len(self.frames) - 1, min(32, len(self.frames))).round().astype(int)
        python = ROOT / ".venv/bin/python"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "source/src") + os.pathsep + str(MODELS / "deps")
        with tempfile.TemporaryDirectory(prefix="mvtap-lift-") as folder:
            packet = Path(folder) / "clip.npz"
            np.savez(
                packet,
                rgb=np.asarray([self.frames[i] for i in ids]).swapaxes(0, 1),
                joints=np.asarray(self.joints)[ids],
                seed=self.seed,
            )
            try:
                result = subprocess.run(
                    [
                        str(python if python.exists() else sys.executable),
                        "-m",
                        "pyrualean.multiview_lift",
                        str(packet),
                    ],
                    env=env,
                    timeout=90,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                info = json.loads(result.stdout.splitlines()[-1])
            except (subprocess.SubprocessError, OSError, ValueError, IndexError) as error:
                return {"status": "unknown", "reason": type(error).__name__}
        return assess(info, tcp_delta)


def verify_identity(evidence, primitives, seed, query):
    """Require the named object at the carried location in two distinct camera views."""
    if not evidence or evidence.get("status") != "confirmed":
        return evidence
    checked = dict(evidence, track_vote=evidence["status"], status="unknown", identity_votes={})
    segmenter = getattr(primitives, "sam3_client", None)
    if not query or segmenter is None:
        return checked
    obs = tools._obs(primitives)
    delta = np.asarray(evidence["tcp_motion_m"])
    for camera in CAMERAS:
        view = tools._view(camera, tools._shown(obs))
        if view is None:
            continue
        row, col, depth = view.project(np.array([seed, np.asarray(seed) + delta]))
        height, width = view.shape
        if not np.all(
            (depth > 0) & (row >= 0) & (row < height - 1) & (col >= 0) & (col < width - 1)
        ):
            continue
        image = obs.get("vision", {}).get(camera, {}).get("color")
        if image is None:
            continue
        try:
            result = segmenter.segment(image, text_prompt=query)
        except (OSError, RuntimeError, ValueError):
            continue
        if not result.found:
            continue
        mask = np.asarray(result.mask, dtype=bool)
        if mask.shape != tuple(view.shape):
            continue
        before, after = mask[np.rint(row).astype(int), np.rint(col).astype(int)]
        vote = (
            "carried"
            if after and not before
            else "stationary"
            if before and not after
            else "ambiguous"
        )
        checked["identity_votes"][camera] = vote
    votes = list(checked["identity_votes"].values())
    if votes.count("carried") >= 2 and "stationary" not in votes:
        checked["status"] = "confirmed"
    return checked


def assess(info, tcp_delta):
    path = info.get("displacement_m", [])
    if not path or path[0] is None or path[-1] is None:
        return {"status": "unknown", "reason": info.get("reason", "missing_endpoint")}
    delta = np.asarray(path[-1]) - path[0]
    # A substantial lift must carry the target in the same direction.
    # Require the measured displacement to be closer to following the gripper than
    # to standing still, within half of the demonstrated lift.
    confirmed = (
        tcp_delta[2] >= 0.05
        and delta[2] >= 0.05
        and np.linalg.norm(delta - tcp_delta) <= 0.5 * np.linalg.norm(tcp_delta)
    )
    stationary = tcp_delta[2] >= 0.05 and np.linalg.norm(delta) < 0.25 * np.linalg.norm(tcp_delta)
    return {
        "status": "confirmed" if confirmed else "unknown",
        "target_remained_at_start": bool(stationary),
        "target_motion_m": delta.tolist(),
        "tcp_motion_m": np.asarray(tcp_delta).tolist(),
        "views": info["views"],
    }


if __name__ == "__main__":
    import torch

    torch.set_num_threads(4)
    packet = np.load(sys.argv[1])
    net = load_model(MODELS / "MV-TAP", MODELS / "mv-complete.ckpt", "cpu")
    joints = [dict(zip(("left", "right"), q)) for q in packet["joints"]]
    print(
        json.dumps(
            predict(net, packet["rgb"], joints, list(range(len(joints))), packet["seed"], "cpu")
        )
    )
