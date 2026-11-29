"""Paired short rollouts with exact archived prefixes and scoring-only simulator truth."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from replay import AppLauncher, Motion, ROOT, held_item_checks, make_environment, pose
from pyrualean.hosts import robodojo_kinematics as kin, robodojo_sight as sight
from pyrualean.hosts.sam3_service import RemoteSam3
from pyrualean.multiview_lift import CAMERAS, MODELS, views

sys.path.insert(0,str(ROOT/"validation/pretrained-transfer"))
from robot_plan import native_grasp_plan
from relative_pose_recovery import bind_role, initialize_mate, solve

CASES = {
    "power-bank": dict(task="general_pickup",folder="outputs/precision-active-view-ab/general_pickup-7/on",
                       seed=7,start=25,end=27,kind="grasp",query="black power bank",truth=["target"]),
    "block-grasp": dict(task="stack_blocks",folder="outputs/precision-active-view-ab/stack_blocks-1/on",
                       seed=1,start=28,end=32,kind="grasp",query="black block",truth=["block_2"]),
    "block-place": dict(task="stack_blocks",folder="outputs/rgb3d-closed-loop-ab/stack_blocks-53/baseline",
                       seed=53,start=146,end=150,kind="mate",
                       query="Set the held block squarely on top of the nearby distinct block beneath the gripper.",
                       roles=["block","block"],truth=["block_0","block_1"]),
    "tube-insert": dict(task="insert_tubes",folder="logs/robodojo-fusion-20261114/completed/09-A-l54-r1",
                       seed=54,start=75,end=76,kind="mate",
                       query="Align the lower tip of the held tube with the vacant rack opening immediately below it and seat it upright.",
                       roles=["clear tube with orange cap","blue tube rack"],truth=["tube0"]),
}


def capture(motion):
    obs = motion.bridge.get_obs()
    return dict(rgb=np.stack([obs["vision"][c]["color"] for c in CAMERAS]),
                **{a:motion.tools._joints(obs["state"],a) for a in kin.ARMS})


def worker(folder, packet, mode, suffix):
    name=mode+str(packet.get("order",[0])[0]) if mode=="cloud" else mode
    src,dest=folder/f"{name}-input.npz",folder/f"{name}-output.{suffix}"
    np.savez_compressed(src,**packet)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(
        ROOT/"source/src",ROOT/"validation/pretrained-transfer",MODELS/"deps",MODELS/"map-anything-main"))))
    env.pop("PYTHONHOME",None)
    with (folder/f"{name}.log").open("w") as log:
        subprocess.run([str(ROOT/".venv/bin/python"),str(Path(__file__).with_name("recovery_sensor.py")),
                        mode,str(src),str(dest)],env=env,stdout=log,stderr=subprocess.STDOUT,
                       check=True,timeout=270)
    return json.loads(dest.read_text()) if suffix=="json" else np.load(dest)


def run_actions(motion, rows):
    return [motion.execute(row["tool"],row["kwargs"]) for row in rows]


def learned_grasp(motion, query, folder, fallback):
    packet=capture(motion)
    image=packet["rgb"][0]
    sam=motion.primitives.sam3_client
    found=sam.segment_all(image,text_prompt=query,min_score=.15)
    if not found:
        return [],{"status":"no_selected_instance"}
    view=sight.head_view()
    r,c,_=view.project(fallback["xyz"])
    selected=min(found,key=lambda s:np.min(np.linalg.norm(np.argwhere(s.mask)-[r,c],axis=1)))
    packet["mask"]=np.asarray(selected.mask,bool)
    poses=worker(folder,packet,"grasp","json")
    chosen=native_grasp_plan(poses,{a:packet[a] for a in kin.ARMS},
                             motion.commands["move_pose"].args[1])
    if not chosen:
        return [],{"status":"no_reachable_6d","candidates":len(poses)}
    arm,item,path=chosen
    pitch,yaw,roll=kin.angles(np.asarray(item["rot"]))
    params=dict(arm=arm,pitch=pitch,yaw=yaw,roll=roll)
    actions=[]
    for target,route in zip(path[:2],("auto","line")):
        move=motion.execute("move_pose",dict(params,xyz=target,gripper=-1,path=route))
        actions.append(move)
        if not move["result"].get("reached"):
            return actions,{"status":"approach_incomplete","candidates":len(poses),"selected":item}
    actions.append(motion.execute("grip",dict(arm=arm,gripper=1)))
    actions.append(motion.execute("move_pose",dict(params,xyz=path[2],gripper=1,path="line")))
    return actions,{"status":"attempted","candidates":len(poses),"selected":item,"arm":arm}


def relative_mate(motion,query,role_queries,folder,remaining):
    packet=capture(motion)
    packet["intent"]=query
    arm=remaining[0]["kwargs"]["arm"]
    indices=[CAMERAS.index(f"cam_{arm}_wrist"),0]
    cameras=views({a:packet[a] for a in kin.ARMS})
    images=[packet["rgb"][i] for i in indices]
    tcp=motion.tcp(arm)
    seeds=[np.asarray(cameras[i].project(tcp)[:2]) for i in indices]
    masks=[bind_role(im,motion.primitives.sam3_client,query,seed,j==0)
           for j,(im,query,seed) in enumerate(zip(images,role_queries,seeds))]
    packet.update(role_masks=np.stack(masks),selection_cameras=np.asarray(indices))
    roles=worker(folder,packet,"select","json")
    from contextlib import ExitStack
    with ExitStack() as stack:
        data=[stack.enter_context(worker(folder,dict(packet,order=[i,*[j for j in range(3) if j!=i]]),"cloud","npz"))
              for i in indices]
        tracks,sites,axes=initialize_mate(images,masks,roles,data,[cameras[i] for i in indices])
    aligned,actions,history=solve(motion,dict(arm=arm),lambda:capture(motion),indices,*tracks,*sites,axes)
    if aligned:
        release=next(r for r in remaining if r["tool"]=="grip" and r["kwargs"]["gripper"]<0)
        actions.append(motion.execute(release["tool"],release["kwargs"]))
        q=motion.tools._joints(motion.bridge.get_obs()["state"],arm)
        angles=kin.angles(kin.fk(arm,q)[:3,:3])
        actions.append(motion.execute("move_pose",dict(arm=arm,xyz=(motion.tcp(arm)+[0,0,.075]).tolist(),
                        pitch=angles[0],yaw=angles[1],roll=angles[2],path="line",gripper=-1)))
    return actions,dict(status="aligned" if aligned else "not_aligned",landmarks=roles,poses=history)


def evaluation(env,case,before,motion,pre_settle):
    # Simulator object pose, reward checks, and names are scorer inputs only.
    if case["kind"]=="grasp":
        name=case["truth"][0]
        current=pose(env,name)[0]
        rise=float(current[2]-before[name][2])
        distance=float(min(np.linalg.norm(current-motion.tcp(a)) for a in kin.ARMS))
        settle_drift=float(np.linalg.norm(current-pre_settle[name]))
        return dict(success=rise>=.05 and distance<=.085 and settle_drift<=.005,lift_mm=rise*1000,
                    tcp_distance_mm=distance*1000,settle_drift_mm=settle_drift*1000)
    if case["task"]=="insert_tubes":
        result=held_item_checks(env,case["truth"][0])
        return dict(success=all(result),checks=dict(zip(("depth","in_rack","upright"),result)))
    rm=env.reward_manager
    result=bool(rm.check_once(rm.is_stacked(label_list=case["truth"],
                                           xy_threshold=env._stacked_xy_thresholds()),0))
    return dict(success=result,stable_selected_stack=result,positions={k:pose(env,k)[0].tolist() for k in case["truth"]})


def branch(env,case,variant,folder,sam):
    folder.mkdir(parents=True,exist_ok=True)
    env.reset(seed=[case["seed"]])
    env.is_episode_end=lambda:False
    env.run_reward()
    if hasattr(env,"get_score"):
        env.get_score()
    motion=Motion(env)
    motion.primitives.sam3_client=sam
    lines=(ROOT/case["folder"]/"calls.jsonl").read_text().splitlines()
    calls=[c for c in map(json.loads,lines) if c["stateful"]]
    run_actions(motion,[r for r in calls if r["index"]<case["start"]])
    remaining=[r for r in calls if case["start"]<=r["index"]<=case["end"]]
    before={k:pose(env,k)[0].copy() for k in case["truth"]}
    initial=capture(motion)
    joints={a:initial[a] for a in kin.ARMS}
    Image.fromarray(initial["rgb"][0]).save(folder/"before.png")
    try:
        if variant=="baseline":
            actions=run_actions(motion,remaining)
            if case["kind"]=="grasp" and remaining[-1]["tool"]=="grip":
                action=dict(remaining[0]["kwargs"])
                action.update(xyz=[*action["xyz"][:2],.91],gripper=1,path="auto")
                actions.append(motion.execute("move_pose",action))
            info={"status":"recorded_actions"}
        elif case["kind"]=="grasp":
            actions,info=learned_grasp(motion,case["query"],folder,remaining[0]["kwargs"])
        else:
            actions,info=relative_mate(motion,case["query"],case["roles"],folder,remaining)
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
        actions,info=[],dict(status="unavailable",error=str(exc))
    pre_settle={k:pose(env,k)[0].copy() for k in case["truth"]}
    for _ in range(32):
        env.sim_step(render=False)
    motion.bridge.observation=None
    Image.fromarray(capture(motion)["rgb"][0]).save(folder/"after.png")
    result=dict(**info,case=case["query"],variant=variant,
                checkpoint=dict(joints=joints,positions={k:v.tolist() for k,v in before.items()}),
                actions=actions,score=evaluation(env,case,before,motion,pre_settle))
    (folder/"result.json").write_text(json.dumps(result,indent=2))
    print(folder.name,result["status"],result["score"],flush=True)


if __name__=="__main__":
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",required=True,choices=sorted({c["task"] for c in CASES.values()}))
    parser.add_argument("--out",type=Path,required=True)
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    add_zero_delay_kit_args(args)
    app=AppLauncher(args).app
    try:
        env=make_environment(app,args.task,need_planner=False)
        sam=RemoteSam3("http://127.0.0.1:47821")
        for name,case in CASES.items():
            if case["task"]==args.task:
                for mode in ("baseline","model"):
                    dest=args.out/name/mode
                    if not (dest/"result.json").exists():
                        branch(env,case,mode,dest,sam)
    finally:
        if "env" in locals():
            env.close()
        app.close()
