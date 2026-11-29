from pathlib import Path
import numpy as np
from heldout import read,save
from score_cycle import world_triangles,surface_point

base=Path(__file__).resolve().parent/"heldout-runs"
assets=base.parents[3]/"RoboDojo/Assets"
scores=[r for r in read(base/"scores.json") if r["task"]=="hang_mugs"]
rows=[]
for layout in (2,3,4):
    folder=base/f"layout-{layout}"; spec=read(assets/f"Eval_Layout/RoboDojo/arx_x5/0/hang_mugs_{layout}.json")
    for i,(r,old) in enumerate(zip(read(folder/"locked/results.json"),[o for o in scores if o["layout"]==layout],strict=True)):
        m=next(m for m in spec["Rigid"]["mug"] if m["label"]==old["target"])
        error=None
        if r["best"]:
            tri=world_triangles(assets/f"Object/RoboDojo/Rigid/mug/{m['category_idx']:05d}/object.usdz",r["source_poses"][old["target"]])
            ref=surface_point(tri,r["source_meta"],r["best"]["source_rc"])
            if ref is not None:error=float(1000*np.linalg.norm(ref-r["best"]["xyz_m"]))
        rows.append(dict(layout=layout,query=old["query"],branch=r["branch"],returned=r["best"] is not None,
                         error_mm=error,check=r["check"],old_error_mm=old["error_mm"],old_check=r["original_check"]))
save(base/"locked-scores.json",rows)
for r in rows:print(r["layout"],r["branch"],r["error_mm"],r["check"],'old',r["old_error_mm"],r["old_check"])
