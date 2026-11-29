"""Compare RGB geometry on identical archived sensor packets, then score offline."""
import json
import sys

import numpy as np

from archive import OUT, ROOT, views
from scene_score import landmark_geometry
from score_live import target
from score_contact_localization import cap_local
from pyrualean.hosts.robodojo_kinematics import TABLE_Z
from pyrualean.mast3r_auto_v36 import inside, meta, consistent_source_points
from pyrualean.mast3r_geometry import Mast3rMatcher, triangulate

DEST = OUT.parent / "rgb3d-closed-loop-ab"


def infer():
    assets = ROOT/"assets/multiview"
    matcher = Mast3rMatcher(assets/"mast3r", assets/"model", sample_stride=4)
    rows = {}
    for file in sorted((OUT/"live").glob("*/baseline/input.npz")):
        with np.load(file) as packet:
            camera = int(packet.get("source_camera", 0))
            rgb, mask = packet["rgb"], packet["mask"]
            cameras = [meta(v) for v in views({k:packet[k] for k in ("left","right")})]
            xyz, rc, sigmas = [], [], []
            for i in range(len(rgb)):
                if i==camera:
                    continue
                pairs = matcher.match(rgb[camera],rgb[i])
                first, second = pairs["rc_a"], pairs["rc_b"]
                fit = triangulate(cameras[camera],cameras[i],first,second)
                keep = inside(mask,first) & fit["accepted"] & (fit["xyz_m"][:,2]>=TABLE_Z-.005)
                xyz.extend(fit["xyz_m"][keep])
                rc.extend(first[keep])
                sigmas.extend(fit["sigma_m"][keep])
            surface = None
            count = 0
            if xyz:
                points = np.asarray(xyz)
                ids,_ = consistent_source_points(points,np.asarray(rc),np.asarray(sigmas))
                count = len(ids)
                if count>=12:
                    surface = [*np.median(points[ids,:2],axis=0),np.quantile(points[ids,2],.8)]
            key = file.parents[1].name
            rows[key] = {"surface":surface,"points":count}
            (DEST/"mast3r-predictions.json").write_text(json.dumps(rows,indent=2))
            print(key,count,flush=True)


def score():
    mast = json.loads((DEST/"mast3r-predictions.json").read_text())
    cached = json.loads((OUT.parent/"contact-localization-ab/skill-geometry.json").read_text())
    rows = []
    methods = ("baseline","mapanything","mast3r")
    for scene, data in sorted(mast.items()):
        task, layout = scene.rsplit("-",1)
        label = target(task,int(layout))
        report = json.loads((OUT/"live"/scene/"baseline/result.json").read_text())
        frame = report["scoring_trajectory"][0]
        reference = landmark_geometry(task,int(layout),frame["positions"])[label]
        current = report["perception"]["original"]
        estimates = {"baseline":[*current["center_xyz"][:2],current["top_z"]],
                     "mapanything":cached[scene],"mast3r":data["surface"]}
        truth = np.asarray([*reference["center"][:2],reference["top"]])
        if task=="press_by_number":
            truth = np.asarray(frame["positions"][label])+cap_local(2,frame["ratios"][label])
        for method in methods:
            estimate = estimates[method]
            xyz = None if estimate is None else (np.asarray(estimate)-truth)*1000
            rows.append({"scene":scene,"method":method,"xyz":estimate,
                         "xy_mm":None if xyz is None else float(np.linalg.norm(xyz[:2])),
                         "z_mm":None if xyz is None else float(abs(xyz[2])),
                         "error_mm":None if xyz is None else float(np.linalg.norm(xyz))})
    summary={}
    for method in methods:
        group = [r for r in rows if r["method"]==method]
        errors = [r["error_mm"] for r in group if r["error_mm"] is not None]
        summary[method] = {"available":len(errors),"total":len(group),
                           "median_available_mm":float(np.median(errors)) if errors else None,
                           "loss_mm":float(np.mean([min(r["error_mm"],50) if r["error_mm"] is not None else 50 for r in group]))}
    (DEST/"geometry-comparison.json").write_text(json.dumps({"rows":rows,"summary":summary},indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    (infer if sys.argv[1]=="infer" else score)()
