"""Compare the original gate with a single alternate-view retry for missing checks."""
import numpy as np
import cv2
from locked_cups import root,read,save,camera,calibrated_view,match,rough_target


def decide(d,i,r,original,views,plan,retry):
    best,check=r["best"],r["check"]
    if best is None:return dict(allow=False,reason="no_estimate")
    if check["ok"]:return dict(allow=True,reason="first_check")
    if check["reason"]!="no_match":return dict(allow=False,reason="failed_first_check")
    if retry is None:raise ValueError("Missing planned retry shot")
    for label,pose in r["source_poses"].items():
        actual=retry["offline_ground_truth"][label]
        if np.linalg.norm(np.subtract(pose["position_m"],actual["position_m"]))>.001 or abs(np.dot(pose["quat_wxyz"],actual["quat_wxyz"]))<.99999:
            raise ValueError("Scene moved across measurements")
    previous=views["close"] if r["branch"]=="change_view" else original
    samples=[camera(d,s,"cam_right_wrist") for s in (previous,retry)]
    metas=[s[0] for s in samples]
    cams=list(map(calibrated_view,metas))
    distances=[float(np.linalg.norm(cams[1].pos-pos)) for pos in (cams[0].pos,calibrated_view(r["source_meta"]).pos,calibrated_view(views["check"]["cameras"]["cam_right_wrist"]).pos)]
    if min(distances)<.03:return dict(allow=False,reason="insufficient_baseline",distances_m=distances)
    grays=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for _,im in samples]
    anchor=rough_target(calibrated_view(original["cameras"]["cam_head"]),plan["center"])
    # Reuse the first measurement's wrist feature, not its source-camera ray or fitted depth.
    repeat=match(best["forward"]["rc"],cams,grays,metas,anchor)
    xyz=repeat["xyz_m"]
    delta=float(1000*np.linalg.norm(np.subtract(xyz,best["xyz_m"]))) if xyz is not None else None
    return dict(allow=delta is not None and delta<=5,reason="no_retry_match" if xyz is None else "retry_comparison",
                delta_mm=delta,distances_m=distances,repeat=repeat)

rows=[]
for layout in (2,3,4):
    d=root/f"layout-{layout}"
    inputs=[read(d/p) for p in ("locked/results.json","object-views.json","locked-views.json","locked/plan.json","retry-views.json")]
    for i,(r,obj,views,plan,retry) in enumerate(zip(*inputs,strict=True)):
        decision=decide(d,i,r,obj,views,plan,retry)
        rows.append(dict(layout=layout,target=i+1,first_allow=bool(r["check"] and r["check"]["ok"]),
                         retried=retry is not None,**decision))
# Ground truth enters only after all release decisions are fixed.
truth=read(root/"locked-scores.json")
for row,t in zip(rows,truth,strict=True):
    assert row["layout"]==t["layout"]
    row.update(query=t["query"],error_mm=t["error_mm"])
    print(row["layout"],row["target"],row["reason"],row.get("delta_mm"),row["allow"],row["error_mm"])
save(root/"retry-scores.json",rows)
