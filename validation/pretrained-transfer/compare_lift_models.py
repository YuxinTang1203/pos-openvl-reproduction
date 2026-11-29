"""Compare semantic pointing and optical flow on frozen public observations of a lift."""

import argparse
import json
import hashlib
import cv2
import numpy as np
from pyrualean.semantic_lift import classify, point_locations
from archive import BASE, OUT, ROOT, frames, records, robot_joints, videos, views
from pyrualean.hosts import robodojo_kinematics as kin

DEST = ROOT / "outputs/grasp-model-comparison"


def joints_packet(values):
    return dict(zip(("left", "right"), values))


def archive_packets():
    for path in sorted(OUT.glob("*-*/*/tracks.json")):
        folder = BASE / path.parent.relative_to(OUT)
        calls = [a for a in records(folder / "calls.jsonl") if a["stateful"]]
        ends = np.cumsum([0] + [a["env_steps"] or 0 for a in calls])
        joints = robot_joints(folder)
        events = records(folder / "observation_phases/events.jsonl")
        for t in json.loads(path.read_text()):
            if t["kind"] != "grasp" or not t.get("times"):
                continue
            end = t["after_step"]
            arm = t["arm"]
            report = next(
                (
                    r
                    for r in events
                    if r["type"] == "precision_execution"
                    and r["source_step"] == t["source_step"]
                    and r["arm"] == arm
                ),
                {},
            )
            ref = report.get("reference") or {}
            if ends[end] not in joints:
                continue
            tcp = [
                kin.tcp(kin.fk(arm, joints[i][arm])) for i in (ends[end - 1], ends[end])
            ]
            times = [t["times"][0], t["times"][-1]]
            rgb = frames(videos(folder), times).swapaxes(0, 1)
            yield dict(
                key=f"{folder.relative_to(BASE)}/{arm}-{end}",
                rgb=rgb,
                seed=np.asarray(t["seed"]),
                delta=tcp[1] - tcp[0],
                query=ref.get("target"),
                joints=[joints[i] for i in times],
            )


def live_packets():
    for p in sorted((DEST / "live").glob("*/*/lift-*.npz")):
        with np.load(p) as d:
            yield dict(
                key=str(p.relative_to(DEST)),
                rgb=d["rgb"][[0, -1]],
                seed=d["seed"],
                delta=d["delta"],
                query=str(d["query"]),
                joints=[joints_packet(q) for q in d["joints"][[0, -1]]],
            )


def projections(packet):
    coords = []
    for state, offset in [
        (packet["joints"][0], np.zeros(3)),
        (packet["joints"][-1], np.zeros(3)),
        (packet["joints"][-1], packet["delta"]),
    ]:
        pixels = []
        for cam in views(state):
            row, col, z = cam.project(packet["seed"] + offset)
            pixels.append(np.array([col, row]) if z > 0 else np.array([np.nan, np.nan]))
        coords.append(pixels)
    return np.asarray(coords)


def raft_points(net, packet, projs, device):
    import torch

    im = np.array([[cv2.resize(v, (384, 288)) for v in step] for step in packet["rgb"]])
    a, b = torch.as_tensor(im, device=device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
    with torch.inference_mode():
        flows = (
            net(torch.cat([a, b]), torch.cat([b, a]), num_flow_updates=12)[-1]
            .cpu()
            .numpy()
        )
    out = []
    for i, xy in enumerate(projs[0]):
        delta = []
        if np.isfinite(xy).all():
            for off in ([0, 0], [-3, 0], [3, 0], [0, -3], [0, 3]):
                x, y = np.rint(xy * 0.6 + off).astype(int)
                if not 0 <= x < 384 or not 0 <= y < 288:
                    continue
                f = flows[i, :, y, x]
                x2, y2 = np.rint([x + f[0], y + f[1]]).astype(int)
                if (
                    0 <= x2 < 384
                    and 0 <= y2 < 288
                    and np.linalg.norm(f + flows[i + 3, :, y2, x2]) <= 2
                ):
                    delta.append(f)
        out.append(xy + np.median(delta, axis=0) / 0.6 if len(delta) >= 3 else None)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["raft", "molmo"])
    p.add_argument("split", choices=["archive", "live"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    import torch

    torch.set_num_threads(3)
    if args.model == "raft":
        from torchvision.models.optical_flow import raft_small

        weights = ROOT / "assets/pretrained-transfer/raft-small.pth"
        assert hashlib.sha256(weights.read_bytes()).hexdigest().startswith("01064c6d")
        net = raft_small()
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        net.to(args.device).eval()
    else:
        from pyrualean.molmo_point import load_model

        proc, net = load_model(ROOT / "assets/multiview/molmo2-er")
    dest = DEST / f"{args.model}-{args.split}.json"
    data = {}
    for item in live_packets() if args.split == "live" else archive_packets():
        proj = projections(item)
        if args.model == "raft":
            points = raft_points(net, item, proj, args.device)
        elif item["query"] and not item["query"].startswith("binding"):
            points = point_locations(proc, net, item["rgb"][-1], item["query"])
        else:
            points = [None] * 3
        data[item["key"]] = classify(points, proj[1], proj[2], item["delta"])
        dest.write_text(json.dumps(data, indent=2) + "\n")
        print(item["key"], data[item["key"]]["status"], flush=True)


if __name__ == "__main__":
    main()
