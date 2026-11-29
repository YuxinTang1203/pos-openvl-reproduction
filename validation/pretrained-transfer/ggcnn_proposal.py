"""Run released GG-CNN or GR-ConvNet weights on a calibrated top-down depth or RGB-D crop."""

import sys
import numpy as np
from scipy import ndimage
import torch
from pyrualean.hosts.robodojo_kinematics import TABLE_Z


def load_ggcnn(directory):
    sys.path.insert(0, str(directory))
    from ggcnn import GGCNN

    net = GGCNN().eval()
    net.load_state_dict(
        torch.load(
            directory / "ggcnn_weights_cornell/ggcnn_epoch_23_cornell_statedict.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    return net


def load_grconvnet(directory):
    sys.path.insert(0, str(directory))
    from inference.models.grconvnet3 import GenerativeResnet
    from inference.models.grasp_model import ResidualBlock

    allowed = [
        GenerativeResnet,
        ResidualBlock,
        torch.nn.Dropout,
        torch.nn.Conv2d,
        torch.nn.ConvTranspose2d,
        torch.nn.BatchNorm2d,
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(
            directory
            / "trained-models/jacquard-rgbd-grconvnet3-drop0-ch32/epoch_48_iou_0.93",
            weights_only=True,
            map_location="cpu",
        ).eval()


def propose(world, target, directory, colors=None, candidates=False):
    net = load_ggcnn(directory) if colors is None else load_grconvnet(directory)
    origin = np.median(world[target, :2], axis=0)
    pitch = 0.0015  # 45 cm square top-down workspace, 300 pixels.
    xy = (world[:, :2] - origin) / pitch
    c = np.rint(150 + xy[:, 0]).astype(int)
    r = np.rint(150 - xy[:, 1]).astype(int)
    use = (c >= 0) & (c < 300) & (r >= 0) & (r < 300)
    height = np.full((300, 300), -np.inf, dtype=np.float32)
    np.maximum.at(height, (r[use], c[use]), world[use, 2] - TABLE_Z)
    nearest = ndimage.distance_transform_edt(
        ~np.isfinite(height), return_distances=False, return_indices=True
    )
    depth = -height[tuple(nearest)]
    depth -= depth.mean()
    channels = np.clip(depth, -1, 1)[None]
    if colors is not None:
        texture = np.zeros((300, 300, 3), np.float32)
        ordered = np.flatnonzero(use)[np.argsort(world[use, 2], kind="stable")]
        texture[r[ordered], c[ordered]] = colors[ordered] / 255.0
        rgb = texture[tuple(nearest)]
        channels = np.concatenate([channels, (rgb - rgb.mean()).transpose(2, 0, 1)])
    with torch.inference_mode():
        pred = net(torch.from_numpy(channels)[None])
    quality, cos2, sin2, width = [
        ndimage.gaussian_filter(a.squeeze().numpy(), 2) for a in pred
    ]
    support = np.zeros((300, 300), bool)
    support[r[target & use], c[target & use]] = True
    valid = support & (width > 0) & (150 * pitch * width <= 0.1114)
    if not valid.any():
        return None

    def proposal(y, x):
        return dict(
            offset=[(x - 150) * pitch, (150 - y) * pitch],
            yaw=float(np.rad2deg(np.arctan2(sin2[y, x], cos2[y, x])) / 2),
            quality=float(quality[y, x]),
            width=float(width[y, x] * 150 * pitch),
        )

    if not candidates:
        return proposal(
            *np.unravel_index(np.argmax(np.where(valid, quality, -np.inf)), valid.shape)
        )
    from pyrualean.hosts.robodojo_sight import OWN_FINGER_THICK_M

    eligible = np.argwhere(valid)
    rows = []
    for y, x in eligible[np.argsort(-quality[valid], kind="stable")]:
        item = proposal(y, x)
        if all(
            np.linalg.norm(np.subtract(item["offset"], old["offset"]))
            >= OWN_FINGER_THICK_M / 2
            for old in rows
        ):
            rows.append(item)
        if len(rows) >= 32:
            break
    return rows
