"""Score every prespecified target; a missing target mesh hit cannot count as a hit."""
from pathlib import Path
import numpy as np
from score_cycle import world_triangles,surface_point
from heldout import read,save

here=Path(__file__).resolve().parent
assets=here.parents[2]/"RoboDojo/Assets"
base=here/"heldout-runs"
report=[]
for layout in read(base/"queries.json"):
    d=base/f"layout-{layout}"
    home=read(d/"home.json")["home"]
    task,number=("pour_liquid_into_cup",0) if layout=="pour-0" else ("hang_mugs",int(layout))
    assetspec=read(assets/f"Eval_Layout/RoboDojo/arx_x5/0/{task}_{number}.json")["Rigid"]["mug"]
    # Queries were specified left to right in the reference head camera.
    mugs=sorted(assetspec,key=lambda m:home["offline_ground_truth"][m["label"]]["position_m"][0])
    for i,(m,r,acq) in enumerate(zip(mugs,read(d/"final.json"),read(d/"object-views.json"),strict=True)):
        selected=r["best"]
        shot=acq or home
        label=m["label"]
        row=dict(task=task,layout=number,query=r["query"],target=label,first_return=r["first_return"],
                 object_view=r["object_view"],recaptured=r["recaptured"],returned=bool(selected),
                 first_candidates=r["n"],retry_candidates=r.get("second_n"),error_mm=None)
        if selected:
            tri=world_triangles(assets/f"Object/RoboDojo/Rigid/mug/{m['category_idx']:05d}/object.usdz",
                                shot["offline_ground_truth"][label])
            rc=selected["source_rc"]
            xyz=surface_point(tri,shot["cameras"]["cam_head"],rc)
            row.update(source_rc=rc,xyz_m=selected["xyz_m"],reference_xyz_m=None if xyz is None else xyz.tolist(),
                       error_mm=None if xyz is None else float(1000*np.linalg.norm(np.subtract(selected["xyz_m"],xyz))))
        report.append(row)
save(base/"scores.json",report)
for r in report:
    print(r["layout"],r["query"],r["returned"],r["recaptured"],r["error_mm"])
