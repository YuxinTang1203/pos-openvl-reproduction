"""Validate short-lift receipts on four recorded development clips with SAM 3."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from pyrualean import sam3_grasp
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts.sam3_service import RemoteSam3

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "outputs/grasp-model-comparison"
CASES = (("general_pickup-23", 50), ("general_pickup-41", 40),
         ("stack_blocks-23", 37), ("stack_blocks-41", 36))
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def observation(clip, index, arm, aperture):
    state = {}
    for side, joints in zip(kin.ARMS, clip["joints"][index], strict=True):
        flange = kin.fk(side, joints)
        state.update({
            f"{side}_arm_joint_state": joints,
            f"{side}_ee_pose": [*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])],
            f"{side}_ee_joint_state": aperture if side == arm else 1.,
        })
    # The existing capture stores decimated video. Restore the calibration
    # raster size and flag the source explicitly as recorded data.
    rgb = {camera: {"color": cv2.resize(image, (640, 480))}
           for camera, image in zip(CAMERAS, clip["rgb"][index], strict=True)}
    return {"state": state, "vision": rgb}


def replay(case, end_step, sam, truth):
    folder = ROOT / "live" / case / "verified"
    path = folder / f"lift-{end_step}.npz"
    record = json.loads((folder / "result.json").read_text())
    arm = record["decision"]["arm"]
    opening = next(action["result"]["opening"] for action in record["actions"]
                   if action["tool"] == "grip" and action["input"]["arm"] == arm
                   and action["input"]["gripper"] == 1)
    geometry = record["perception"]["original"]
    with np.load(folder / "input.npz") as packet, np.load(path) as stored:
        clip = {key: stored[key] for key in ("rgb", "joints", "delta")}
        if int(packet.get("source_camera", 0)) != 0:
            raise ValueError("Replay needs the original selected head mask")
        selected = packet["mask"]
    positions = np.stack([kin.tcp(kin.fk(arm, joints))
                          for joints in clip["joints"][:, kin.ARMS.index(arm)]])
    lift_start = positions[-1] - clip["delta"]
    # Use the first arrival at the final pre-lift height as the pre-close
    # reference and the first sample at least 35 mm into the lift.
    start = int(np.flatnonzero(abs(positions[:, 2] - lift_start[2]) < .002)[0])
    after_start = np.arange(len(positions)) > start
    stop = int(np.flatnonzero(after_start & (positions[:, 2] - lift_start[2] >= .035))[0])
    staging = observation(clip, 0, arm, 1.)
    before = observation(clip, start, arm, 1.)
    after = observation(clip, stop, arm, opening)
    env = SimpleNamespace(get_status=lambda: {"step": stop}, get_obs=lambda: after)
    primitives = SimpleNamespace(env=env, sam3_client=sam)
    target = sam3_grasp.bind(primitives, staging, "cam_head", selected, record["query"],
                             geometry["center_xyz"], geometry["top_z"], stop)
    result = sam3_grasp.verify_lift(primitives, target, before, positions[stop] - lift_start,
                                   opening >= .01, arm, staging_obs=staging)
    historical = truth[str(path.relative_to(ROOT))]
    return {"case": case, "source": str(path.relative_to(PROJECT)),
            "preclose_frame_index": start, "short_lift_frame_index": stop,
            "archived_final_correct_lift": historical["truth"], "observation": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    truth = json.loads((ROOT / "score.json").read_text())["molmo"]["live"]
    sam = RemoteSam3(args.sam, timeout_s=20)
    rows = [replay(case, end_step, sam, truth) for case, end_step in CASES]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(row["case"], row["archived_final_correct_lift"], row["observation"]["status"])


if __name__ == "__main__":
    main()
