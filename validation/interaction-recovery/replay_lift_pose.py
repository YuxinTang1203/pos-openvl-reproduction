"""Compare translation and full gripper-motion hypotheses on archived native RGB."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from pycocotools.mask import decode

from pyrualean import sam3_grasp
from pyrualean.interaction_perception import InteractionPerception
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts.sam3_service import RemoteSam3
from score_official import evaluate_lift, records


def rgb_at(video, native_step):
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, native_step)
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(f"{video} has no frame at native step {native_step}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def replay(folder, mask_call, sam, anchor_call=None, anchor_step=None, end_step=None, close_step=None,
           competing=None):
    calls = {c["index"]: c for c in records(folder / "calls.jsonl")}
    call = calls[mask_call]
    report_step = call["kwargs"].get("source_step", anchor_step)
    if close_step is None:
        report = next(e for e in records(folder / "observation_phases/events.jsonl")
                      if e["type"] == "interaction_perception" and e["source_step"] == report_step)
    else:
        logical_step, close = 0, None
        for c in calls.values():
            if c["tool"] == "grip" and c["kwargs"].get("gripper") == 1 and logical_step == close_step:
                close = c
                break
            logical_step += c.get("env_steps") or 0
        if close is None:
            raise ValueError(f"No explicit close at native step {close_step}")
        report = {"arm": close["kwargs"]["arm"], "target": call["kwargs"]["text_prompt"],
                  "preclose_native_step": close_step, "gripper_holding": close["summary"]["holding"],
                  "status": "absent"}
    if anchor_call is not None:
        call = calls[anchor_call]
    source_step = anchor_step if anchor_step is not None else report_step
    arm = report["arm"]
    before_step = report["preclose_native_step"]
    after_step = end_step if end_step is not None else report["after_native_step"]
    frames = {r["step"]: r for r in records(folder / "bench/native-feedback-truth.jsonl")}
    videos = {name: next((folder / "bench/eval_result").rglob(f"*_{name}_*.mp4"))
              for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")}

    def observation(step):
        state = {}
        for side in kin.ARMS:
            joints = frames[step]["joints"][side]
            flange = kin.fk(side, joints)
            state[f"{side}_arm_joint_state"] = joints
            state[f"{side}_ee_pose"] = [*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])]
        return {"state": state, "vision": {cam: {"color": rgb_at(path, step)}
                                           for cam, path in videos.items()}}

    before, after = map(observation, (before_step, after_step))
    current = SimpleNamespace(step=source_step, obs=before)
    primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: {"step": current.step},
                                                      get_obs=lambda: current.obs), sam3_client=sam)
    groundings = [e["payload"] for e in records(folder / "openvl_visual/events.jsonl")
                  if e["type"] == "automatic_perception_result"]

    def binding(call, step):
        camera = call["kwargs"]["camera"]
        geometry = call["summary"]
        grounding = next(p for p in groundings if p["source"]["source_step"] == step
                         and p["source"]["camera"] == camera and p["data"]["query"] == report["target"])
        path = folder / "openvl_visual" / f"{grounding['source']['image_id']}.png"
        original = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        staging = observation(step)
        frame_error = np.abs(original.astype(float) - staging["vision"][camera]["color"]).mean()
        if frame_error > 8:
            raise ValueError(f"Video and archived RGB do not align at native step {step}")
        staging["vision"][camera]["color"] = original
        if "mask_rle" in call["kwargs"]:
            mask = decode(call["kwargs"]["mask_rle"]).astype(bool)
        else:
            id_ = next(r["id"] for r in grounding["artifact_refs"] if r["kind"] == "binding")
            masks = json.loads((folder / "openvl_visual" / f"{id_}.json").read_text())["pred_masks"]
            regions = [decode({"size": grounding["data"]["size"], "counts": m}).astype(bool) for m in masks]
            mask = min(regions, key=lambda m: np.linalg.norm(np.median(np.nonzero(m), axis=1)
                                                            - geometry["centroid_rc"]))
        current.step = step
        target = sam3_grasp.bind(primitives, staging, camera, mask, report["target"],
                                geometry["center_xyz"], geometry["top_z"], step)
        return target, staging, round(float(frame_error), 2)

    target, staging, frame_error = binding(call, source_step)
    first, last = (kin.fk(arm, frames[s]["joints"][arm]) for s in (before_step, after_step))
    resolution = None
    controller = None
    if competing is not None:
        old_call, old_step = competing
        old, old_obs, _ = binding(calls[old_call], old_step)
        perception = InteractionPerception.__new__(InteractionPerception)
        def hand_at(pose, reported_holding):
            return SimpleNamespace(tcp_pos=kin.tcp(pose), eef_quat=kin.quat_wxyz(pose[:3, :3]),
                                   gripper=float(reported_holding))

        hand = hand_at(first, False)
        perception.robo = SimpleNamespace(CLOSE=1, OPEN=-1,
                                         state=lambda: SimpleNamespace(arm=lambda _: hand))
        perception.primitives = primitives
        perception.targets = [(old, old_obs), (target, staging)]
        perception.commands, perception.closed, perception.reports = {}, {}, []
        perception.carried = {}
        perception.active_view = None
        perception.phases = SimpleNamespace(event=lambda *args, **kwargs: None)
        current.step = before_step
        start = perception.before("set_gripper", arm, 1)
        resolution = {"candidate_source_steps": [old_step, source_step],
                      "selected_source_step": start.target.step if start.target else None,
                      "reason": start.reason}
        grip = SimpleNamespace(truncated=False, steps_used=1, holding=report["gripper_holding"])
        perception.after("set_gripper", arm, 1, grip, start)
        current.step, current.obs = after_step, after
        hand = hand_at(last, report["gripper_holding"])
        controller = perception.after("move_to", arm, 0, SimpleNamespace(truncated=False), None)
    current.step, current.obs = after_step, after
    delta = kin.tcp(last) - kin.tcp(first)
    rotation = last[:3, :3] @ first[:3, :3].T
    args = (primitives, target, before, delta, report["gripper_holding"], arm, staging)
    return {"source_step": source_step, "before_step": before_step, "after_step": after_step,
            "source_video_pixel_error": frame_error, "close_binding_resolution": resolution,
            "controller_replay": controller,
            "wrist_turn_deg": round(kin.rotation_error(first[:3, :3], last[:3, :3]), 2),
            "official_run_reading": report["status"],
            "offline_truth": evaluate_lift(frames, arm, source_step, before_step, after_step, target.center),
            "translation_replay": sam3_grasp.verify_lift(*args),
            "rigid_replay": sam3_grasp.verify_lift(*args, rotation=rotation, start_tcp=kin.tcp(first))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--mask-call", type=int, required=True)
    parser.add_argument("--anchor-call", type=int)
    parser.add_argument("--anchor-step", type=int)
    parser.add_argument("--end-step", type=int)
    parser.add_argument("--close-step", type=int)
    parser.add_argument("--competing", type=int, nargs=2, metavar=("CALL", "STEP"))
    parser.add_argument("--sam", default="http://127.0.0.1:47821")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.episode, args.mask_call, RemoteSam3(args.sam, timeout_s=30),
                    args.anchor_call, args.anchor_step, args.end_step, args.close_step, args.competing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print({k: result[k]["status"] for k in ("translation_replay", "rigid_replay")})
