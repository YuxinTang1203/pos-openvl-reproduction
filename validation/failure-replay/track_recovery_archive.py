"""Inspect rigid pair tracking over a recorded unsuccessful approach, without control."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from pyrualean.hosts.sam3_service import RemoteSam3
from pyrualean.multiview_lift import CAMERAS, views
from recovery_sensor import infer, select
from relative_pose_recovery import bind_role, initialize_mate
from pyrualean.hosts import robodojo_sight as sight, robodojo_kinematics as kin

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/"outputs/rgb3d-closed-loop-ab/stack_blocks-53/baseline"
OUT=ROOT/"outputs/pose-recovery-ab/offline-block-place-wrist-v2"


def read_step(step):
    return np.stack([np.array(Image.open(FOLDER/f"steps/{step:04d}/{name}.png").convert("RGB"))
                     for name in CAMERAS])


def main():
    OUT.mkdir(exist_ok=True)
    truth={r["step"]:r for r in map(json.loads,(FOLDER/"bench/native-feedback-truth.jsonl").open())}
    moves=[r for r in map(json.loads,(FOLDER/"calls.jsonl").open()) if r["stateful"]]
    prefix=[r for r in moves if r["index"]<146]
    first=len(prefix)
    boundary=sum(r["env_steps"] or 0 for r in prefix)
    rgb=read_step(first)
    packet=dict(rgb=rgb,intent="Set the held block squarely on top of the nearby distinct block beneath the gripper.",
                **truth[boundary]["joints"])
    report={"boundaries":[]}
    with TemporaryDirectory() as tmp:
        cloud,roles=Path(tmp)/"cloud.npz",OUT/"roles.json"
        try:
            sam=RemoteSam3("http://127.0.0.1:47821")
            first_cameras=views(truth[boundary]["joints"])
            tcp=kin.tcp(kin.fk("right",packet["right"]))
            indices=[2,0]
            images=[rgb[i] for i in indices]
            masks=[bind_role(im,sam,"block",first_cameras[i].project(tcp)[:2],j==0)
                   for j,(im,i) in enumerate(zip(images,indices))]
            packet.update(role_masks=np.stack(masks),selection_cameras=np.asarray(indices))
            select(packet,roles)
            selected=json.loads(roles.read_text())
            data=[]
            for i in indices:
                infer(dict(packet,order=[i,*[j for j in range(3) if j!=i]]),"cloud",cloud)
                with np.load(cloud) as f:
                    data.append({k:f[k] for k in f.files})
            tracks,sites,axes=initialize_mate(images,masks,selected,data,[first_cameras[i] for i in indices])
            for count in range(3):
                frames=read_step(first+count)
                native=boundary+sum(m["env_steps"] or 0 for m in moves[first:first+count])
                cameras=views(truth[native]["joints"])
                sr,st,si=tracks[0].update(frames[indices[0]],cameras[indices[0]])
                dr,dt,di=tracks[1].update(frames[indices[1]],cameras[indices[1]])
                estimate=sr@sites[0]+st-(dr@sites[1]+dt)
                native=boundary+sum(m["env_steps"] or 0 for m in moves[first:first+count])
                scoring=truth[native]["positions"]
                # Only used after both camera poses have been predicted.
                actual=np.subtract(scoring["block_1"],scoring["block_0"])
                report["boundaries"].append(dict(recorded_step=first+count,
                    estimated_offset_m=estimate.tolist(),visible_inliers=[si,di],
                    scorer_object_origin_offset_m=actual.tolist()))
        except (ValueError,RuntimeError,OSError) as exc:
            report["lost_reason"]=str(exc)
    (OUT/"result.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
