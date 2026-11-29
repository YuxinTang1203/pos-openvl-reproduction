"""Measure and independently check the same source pixel before reading scoring poses."""
import numpy as np
import cv2
from PIL import Image
from locked_cups import (root, read, save, camera, calibrated_view, rough_target,
                         wrist_cup, locked_handle, measure, match)


def verify(source, other, check, first, anchor):
    if first is None:return None
    metas=[source[0],check[0]]
    views=list(map(calibrated_view,metas))
    observer=calibrated_view(other[0])
    baseline=float(np.linalg.norm(observer.pos-views[1].pos))
    if baseline<.03:return dict(ok=False,reason="repeat_pose",baseline_m=baseline)
    grays=[cv2.cvtColor(c[1],cv2.COLOR_RGB2GRAY) for c in (source,check)]
    r=match(first["source_rc"],views,grays,metas,anchor)
    xyz=r["xyz_m"]
    gap=float(np.linalg.norm(np.subtract(xyz,first["xyz_m"]))*1000) if xyz is not None else None
    return dict(ok=gap is not None and gap<=5,reason="comparison" if xyz is not None else "no_match",
                delta_mm=gap,baseline_m=baseline,repeat_xyz_m=xyz)

for layout in (2,3,4):
    d=root/f"layout-{layout}";out=d/"locked";rows=[]
    for i,(plan,shot,new,old,old_handle) in enumerate(zip(read(out/"plan.json"),read(d/"object-views.json"),
            read(d/"locked-views.json"),read(d/"final.json"),read(d/"handle-views.json"),strict=True)):
        head=camera(d,shot,"cam_head");wrist=camera(d,shot,"cam_right_wrist")
        anchor=rough_target(calibrated_view(head[0]),plan["center"])
        check=camera(d,new["check"],"cam_right_wrist")
        for reference in list(new.values())+([old_handle] if old["recaptured"] else []):
            for name,pose in shot["offline_ground_truth"].items():
                current=reference["offline_ground_truth"][name]
                if np.linalg.norm(np.subtract(current["position_m"],pose["position_m"]))>.001 or abs(np.dot(current["quat_wxyz"],pose["quat_wxyz"]))<.99999:
                    raise ValueError("Scene changed between views")
        old_other=camera(d,old_handle,"cam_right_wrist") if old["recaptured"] else wrist
        old_check=verify(head,old_other,check,old["best"],anchor)
        best=plan["first"]
        source,other=head,wrist
        branch="first";source_shot=shot;source_name="cam_head";n=plan["n"]
        if best is None:
            close=camera(d,new["close"],"cam_right_wrist")
            if n==0:
                branch="wrist_reference";source,other=close,wrist
                source_shot=new["close"];source_name="cam_right_wrist"
                cup=wrist_cup(close[1],calibrated_view(close[0]),anchor)
                mask=locked_handle(close[1],cup)
                Image.fromarray(mask).save(out/f"wrist-handle-{i}.png")
            else:
                branch="change_view";source,other=head,close
                mask=np.array(Image.open(out/f"head-handle-{i}.png"))
            best,n=measure(source,other,mask,anchor)
        test=verify(source,other,check,best,anchor)
        rows.append(dict(branch=branch,n=n,best=best,check=test,original_check=old_check,
                         source_meta=source[0],source_name=source_name,source_poses=source_shot["offline_ground_truth"]))
    save(out/"results.json",rows)
