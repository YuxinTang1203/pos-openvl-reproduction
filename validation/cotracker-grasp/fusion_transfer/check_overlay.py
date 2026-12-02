"""Replay controlled native wrist clips on the frozen observer before online use."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pyrualean.fusion_dino_reseed import reseed
from pyrualean.fusion_tracking_observer import Target, TrackerEvidence, Window
from pyrualean.hosts import robodojo_kinematics as kin


def replay(folder, out):
    with np.load(folder / 'clip.npz') as packet:
        mask = packet['mask'].astype(bool)
    with np.load(folder / 'multiview.npz') as packet:
        rgb = packet['rgb']
        joints, openings = packet['all_joints'], packet['openings']
        cameras, arm = list(packet['cameras']), str(packet['arm'])
        surface, top, settled = packet['surface'], float(packet['top_z']), int(packet['motion_start'])
    actions = json.loads((folder / 'actions.json').read_text())
    closed = next(action for action in actions if action['tool'] == 'grip')
    preclose = settled - closed['steps']
    camera = 'cam_head'  # The archived original SAM3 mask uses head pixels.
    observer = TrackerEvidence(None, out / 'offline-observer.jsonl', use_dino=True)
    for i in range(len(rgb)):
        state = {}
        for index, side in enumerate(kin.ARMS):
            pose = kin.fk(side, joints[i, index])
            state[f'{side}_ee_pose'] = [*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]
            state[f'{side}_arm_joint_state'] = joints[i, index]
            state[f'{side}_ee_joint_state'] = float(openings[i, index])
        observer.frames.append((i, state, {str(name): rgb[i, index] for index, name in enumerate(cameras)}))
    target = Target(0, camera, 'wooden block', tuple(surface.mean(axis=0)), top, mask)
    index = kin.ARMS.index(arm)
    window = Window(target, preclose, settled, kin.fk(arm, joints[settled, index]))
    started = perf_counter()
    motion = observer.measure(arm, window, len(rgb) - 1)
    # Explicitly exercise DINOv2 even if tracked evidence already succeeds.
    started_dino = perf_counter()
    points, diagnostics = reseed(observer.frames[0], observer.frames[preclose], target, camera)
    return dict(condition=folder.name, motion=motion, dino_probe=diagnostics,
                dino_points=0 if points is None else len(points), dino_seconds=perf_counter() - started_dino,
                wall_s=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('clips', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for folder in sorted(p.parent for p in args.clips.glob('*/multiview.npz')):
        rows.append(replay(folder, args.out))
        print(json.dumps(rows[-1]), flush=True)
    # Include known labels only in the offline report, after producing predictions.
    labels = json.loads((args.clips / 'labels.json').read_text())
    (args.out / 'results.json').write_text(json.dumps(dict(rows=rows, labels=labels), indent=2) + '\n')


if __name__ == '__main__':
    main()
