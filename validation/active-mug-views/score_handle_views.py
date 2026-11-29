"""Compare chosen points with first visual mesh hits on the locked head-camera rays."""
import json
from pathlib import Path
import numpy as np
from score_cycle import world_triangles,surface_point,nearest_surface_distance

here=Path(__file__).resolve().parent
old=here/"run-active"
new=here/"run-handle"
assets=here.parents[2]/"RoboDojo/Assets"
def load(path):
    return json.loads(path.read_text())
mugs=load(assets/"Eval_Layout/RoboDojo/arx_x5/0/hang_mugs_0.json")["Rigid"]["mug"]
original=load(old/"capture.json")
rows=[]
for r in load(new/"comparison.json"):
    i=r["index"]
    mug=mugs[i]
    item=r["selected"]
    shot=original["targets"][i].get("active_capture",original["home"])
    result=dict(index=i,view=r["view"],interior=r["interior"],n=len(r["candidates"]),
                passed=sum(c["xyz_m"] is not None for c in r["candidates"]),returned=item is not None,
                error_mm=None)
    if item:
        triangles=world_triangles(assets/f"Object/RoboDojo/Rigid/mug/{mug['category_idx']:05d}/object.usdz",
                                  shot["offline_ground_truth"][mug["label"]])
        truth=surface_point(triangles,shot["cameras"]["cam_head"],item["source_rc"])
        result.update(xyz_m=item["xyz_m"],reference_xyz_m=None if truth is None else truth.tolist(),
                      nearest_surface_mm=nearest_surface_distance(triangles,np.array(item["xyz_m"]))*1000,
                      error_mm=None if truth is None else float(np.linalg.norm(truth-item["xyz_m"])*1000))
    rows.append(result)
(new/"scored.json").write_text(json.dumps(rows,indent=2))
for r in rows:
    print(r["index"],r["view"],r["interior"],r["n"],r["passed"],r["error_mm"])

# Replay an observable stopping rule; the reference mesh only scores its decisions.
policy=[]
for i in range(len(mugs)):
    attempts=[r for r in rows if r["index"]==i and r["interior"]]
    first,second=attempts
    selected=first if first["returned"] else second
    policy.append(dict(index=i,selected_view=selected["view"],returned=selected["returned"],
                       error_mm=selected["error_mm"],extra_captures=int(not first["returned"])))
(new/"conditional-replay.json").write_text(json.dumps(policy,indent=2))
