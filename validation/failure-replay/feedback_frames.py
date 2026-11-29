"""Capture synchronized native-action RGB, proprioception and separate scoring labels."""
import argparse
import json
from pathlib import Path
import traceback

import numpy as np
from PIL import Image
from replay import AppLauncher, ROOT, Motion, make_environment, pose
from bottleneck import button_ratio

CASES = {
    "miss": ("../precision-active-view-ab/general_pickup-7/on", [(25,28,"target")]),
    "pickup": ("general_pickup-7/on", [(32,42,"target")]),
    "stack": ("final/stack_blocks-1/on", [(19,23,"block_0"),(70,74,"block_2")]),
    "press": ("final/press_by_number-1/on", [(a,b,"button0") for a,b in
              [(14,18),(39,42),(52,55),(65,68),(78,81),(91,94),(104,107)]]),
}


def capture(env, case, out, negative):
    archive, windows = CASES[case]
    folder = ROOT/"outputs/contact-execution-ab"/archive
    saved = json.loads((folder/"result.json").read_text())
    env.reset(seed=[saved["seed"]])
    env.is_episode_end = lambda: False
    motion = Motion(env)
    records = []
    active = None
    def record():
        obs = motion.bridge.get_obs()
        frame = out/f"{len(records):04d}"
        frame.mkdir(parents=True, exist_ok=True)
        for cam,item in obs["vision"].items():
            Image.fromarray(np.asarray(item["color"],dtype=np.uint8)).save(frame/f"{cam}.png")
        state = {k:np.asarray(v).tolist() for k,v in obs["state"].items()}
        label = active[2]
        records.append(dict(frame=frame.name, window=active[0], index=index, state=state,
                            truth_xyz=pose(env,label)[0].tolist(), tcp=motion.tcp(arm).tolist(),
                            ratio=button_ratio(env,label) if case=="press" else None))
    step = motion.bridge.step
    def sampled(action):
        receipt = step(action)
        if active:
            record()
        return receipt
    motion.bridge.step = sampled
    calls = list(map(json.loads,(folder/"calls.jsonl").read_text().splitlines()))
    if case=="miss":
        # The archived high close was followed by reopening. Use the same lift probe
        # as the original bottleneck diagnostic to independently test retention.
        calls = [row for row in calls if row["index"]<=27]
        params = dict(next(row["kwargs"] for row in calls if row["index"]==25))
        params.update(xyz=[*params["xyz"][:2],.91],gripper=1,path="auto")
        calls.append(dict(stateful=True,index=28,tool="move_pose",kwargs=params))
    for row in calls:
        if not row["stateful"]:
            continue
        index,p = row["index"],dict(row["kwargs"])
        arm = p.get("arm")
        active = next((w for w in windows if w[0]<=index<=w[1]),None)
        if active and index==active[0]:
            record()
        if negative and active:
            if case=="press" and index==active[0]:
                p["xyz"]=[*p["xyz"][:2],.84]
            elif case!="press":
                p["gripper"]=-1
        motion.execute(row["tool"],p)
        if active and index==active[1]:
            (out/"frames.json").write_text(json.dumps(records))
        if index==windows[-1][1]:
            break


if __name__=="__main__":
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    parser=argparse.ArgumentParser()
    parser.add_argument("--case",choices=CASES,required=True)
    parser.add_argument("--negative",action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    a=parser.parse_args()
    add_zero_delay_kit_args(a)
    app=AppLauncher(a).app
    try:
        task={"miss":"general_pickup","pickup":"general_pickup","press":"press_by_number","stack":"stack_blocks"}[a.case]
        env=make_environment(app,task,need_planner=False)
        try:
            capture(env,a.case,ROOT/"outputs/feedback-frames"/(a.case+("-negative" if a.negative else "")),a.negative)
        finally:
            env.close()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
