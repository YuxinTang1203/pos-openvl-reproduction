"""Check learned grasps on existing snapshots while the simulator is occupied."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from pyrualean.hosts import robodojo_kinematics as kin, robodojo_sight as sight
from pyrualean.hosts.sam3_service import RemoteSam3
from pyrualean.multiview_lift import CAMERAS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"validation/pretrained-transfer"))

from recovery_sensor import infer
from robot_plan import native_grasp_plan

CASES = (("general_pickup", "black power bank", 3,( -.123,.042,.805)),
         ("stack_blocks", "black block", 2,(.2776,-.1806,.817)))


def main():
    sam = RemoteSam3("http://127.0.0.1:47821")
    for task, query, step, coarse in CASES:
        raw = json.loads((ROOT/f"outputs/bottleneck-interventions/{task}-baseline.json").read_text())
        directory = ROOT/raw["archive"]/f"steps/{step:04d}"
        rgb = np.stack([np.array(Image.open(directory/f"{c}.png").convert("RGB")) for c in CAMERAS])
        joints = raw["before"]["joints"]
        row,col,_ = sight.head_view().project(coarse)
        masks = sam.segment_all(rgb[0],text_prompt=query,min_score=.15)
        path = ROOT/f"outputs/pose-recovery-ab/offline-{task}"
        path.mkdir(exist_ok=True)
        if not masks:
            (path/"result.json").write_text(json.dumps({"candidates":0,"reason":"mask unavailable"}))
            continue
        selected = min(masks,key=lambda x:np.min(np.linalg.norm(np.argwhere(x.mask)-[row,col],axis=1)))
        packet = dict(rgb=rgb,mask=selected.mask,**joints)
        infer(packet,"grasp",path/"poses.json")
        poses = json.loads((path/"poses.json").read_text())
        chosen = native_grasp_plan(poses,joints,{k:[0]*6 for k in joints})
        result = dict(candidates=len(poses),reachable=chosen,archive=str(directory.relative_to(ROOT)))
        (path/"result.json").write_text(json.dumps(result,indent=2))
        print(task,result,flush=True)


if __name__=="__main__":
    main()
