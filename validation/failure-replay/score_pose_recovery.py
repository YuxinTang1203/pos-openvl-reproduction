"""Score only matched successfully restored short replay pairs."""
import json
from pathlib import Path
import sys

import numpy as np

root=Path(sys.argv[1])
cases=("power-bank","block-grasp","block-place","tube-insert")
results=[]
for name in cases:
    paths=[root/name/v/"result.json" for v in ("baseline","model")]
    if not all(p.exists() for p in paths):
        continue
    a,b=[json.loads(p.read_text()) for p in paths]
    first,second=a["checkpoint"],b["checkpoint"]
    max_joint=max(np.max(np.abs(np.subtract(first["joints"][arm],second["joints"][arm])))
                  for arm in first["joints"])
    max_pos=max(np.linalg.norm(np.subtract(first["positions"][k],second["positions"][k]))
                for k in first["positions"])
    matched=max_joint<=.02 and max_pos<=.003
    recovered=matched and not a["score"]["success"] and b["score"]["success"]
    results.append(dict(case=name,matched=bool(matched),checkpoint_joint_rad=float(max_joint),
                        checkpoint_position_mm=float(max_pos*1000),baseline=a["score"],
                        model=b["score"],recovered=bool(recovered),model_status=b["status"],
                        model_native_steps=sum(x["steps"] for x in b["actions"])))
(root/"summary.json").write_text(json.dumps({"finished":len(results),"expected":len(cases),"pairs":results},indent=2))
print(json.dumps(results,indent=2))
