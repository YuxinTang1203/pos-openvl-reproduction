"""Score RGB predictions offline against the simulator's per-mug handle landmarks."""
import json
from pathlib import Path
import numpy as np
from pyrualean.hosts.robodojo_kinematics import rot_from_quat
from pyrualean.openvl_geometry import calibrated_view

here = Path(__file__).resolve().parent
folder = here / "run-active"
assets = here.parents[2] / "RoboDojo/Assets"
layout = json.loads((assets / "Eval_Layout/RoboDojo/arx_x5/0/hang_mugs_0.json").read_text())
mugs = layout["Rigid"]["mug"]
capture = json.loads((folder / "capture.json").read_text())
rows = json.loads((folder / "results.json").read_text())
if len(rows) != len(mugs):
    raise ValueError("Missing predictions")
prior = json.loads((here.parents[1] / "outputs/formal-part-grounding/hang_mugs/layout0-perception-replay.json").read_text())

def score(shot, pixels, target, result):
    landmarks = []
    for mug in mugs:
        name = mug["label"]
        pose = shot["offline_ground_truth"][name]
        path = assets / f"Object/RoboDojo/Rigid/mug/{mug['category_idx']:05d}/metadata.json"
        frame = json.loads(path.read_text())["active"]["functional"]["handle"]["frame"][0]
        landmarks.append(rot_from_quat(pose["quat_wxyz"]) @ frame[:3] + pose["position_m"])
    observations = []
    for c, rc in zip(("cam_head","cam_right_wrist"),pixels,strict=True):
        view = calibrated_view(shot["cameras"][c])
        row,col,z = view.project(np.array(landmarks))
        observations.append({"pixel_rc":rc,"target_anchor_rc":[row[target],col[target]],
                            "anchor_in_frame":bool(z[target]>0 and 0<=row[target]<view.shape[0] and 0<=col[target]<view.shape[1])})
    xyz = result.get("xyz_m")
    return {"views":observations, "distance_to_target_handle_anchor_mm":None if xyz is None else float(1000*np.linalg.norm(np.asarray(xyz)-landmarks[target]))}

for i,(prediction,trial) in enumerate(zip(rows,capture["targets"],strict=True)):
    prediction["fixed_audit"] = score(capture["home"],prior["predictions"][i]["handles_rc"],i,prediction["fixed"])
    prediction["active_audit"] = score(trial.get("active_capture",capture["home"]),prediction["handles_rc"],i,prediction["active"])
(folder/"scored.json").write_text(json.dumps(rows, indent=2))
