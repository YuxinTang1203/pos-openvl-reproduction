"""Learned 3D and grasp predictions from sensor packets without simulator access."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from pyrualean.metric_surface import estimate_scale, load_model, reconstruct
from pyrualean.multiview_lift import MODELS, views
from pyrualean.hosts.robodojo_native import _png
from pyrualean.task_relations import ask_image_json


def infer(packet, mode, out):
    import torch
    torch.set_num_threads(6)
    model = load_model(MODELS/"map-verified.safetensors",MODELS/"config.json",
                       MODELS/"torch/hub/facebookresearch_dinov2_main","cpu")
    cameras = views({a:packet[a] for a in ("left","right")})
    order=list(packet.get("order",np.arange(len(cameras))))
    rgb=packet["rgb"][order]
    pc, _, rc, transform = reconstruct(model,rgb,[cameras[i] for i in order])
    if mode == "grasp":
        from grasp import load, predict
        target = packet["mask"][rc[:,0],rc[:,1]]
        scale = estimate_scale(pc,target,transform)
        if scale is None:
            out.write_text("[]")
            return
        # Use the same metric scale for object and obstacles in the network input.
        net, config = load(MODELS/"contact-inference","cpu")
        result = predict(net,config,(pc*scale).astype(np.float32),target,transform,"cpu")
        out.write_text(json.dumps(result))
        return
    np.savez_compressed(out,pc=pc,rc=rc,c2w=transform)


def select(packet, out):
    image_indices=packet.get("selection_cameras",np.array([0,0]))
    images=[packet["rgb"][i].copy() for i in image_indices]
    intent = str(packet["intent"])
    masks = packet.get("role_masks")
    if masks is not None:
        for rgb,mask,color in zip(images,masks,((255,100,255),(90,255,255))):
            contours,_=cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb,contours,-1,color,1)
    value = ask_image_json(_png(np.concatenate(images,axis=1)),f"""A robot is holding an item. Goal: {intent}
Left panel shows the held item (magenta outline), right panel shows the receiver (cyan outline).
Select the physical contact points, one on the held object's visible surface and one on the
receiver. For a recess select its visible rim if the geometric center is hidden.
Return normalized [x,y] pairs from 0 to 1000 over the combined image. The held source uses x<500, and the receiver uses x>500. No depth estimates.
The schema is {{"source":[400,500],"destination":[500,500],
"source_axis":[[400,440],[400,500]],"destination_axis":[[500,440],[500,500]]}}.
The numbers above show the format only. The two axes must point in the same direction when
correctly aligned. Use null for a hidden landmark or an axis that cannot be observed.
""")
    for panel,keys in enumerate((("source","source_axis"),("destination","destination_axis"))):
        for key in keys:
            point = value.get(key)
            if point is None:
                continue
            try:
                raw=np.asarray(point,dtype=float)
                if raw.shape not in ((2,),(2,2)):
                    raise ValueError("invalid landmark shape")
                raw[...,0]=2*raw[...,0]-panel*1000
                value[key]=raw.tolist() if np.isfinite(raw).all() and np.all((raw>=0)&(raw<=1000)) else None
            except (TypeError,ValueError):
                value[key]=None
    out.write_text(json.dumps(value))


if __name__=="__main__":
    mode,src,dest=sys.argv[1:]
    with np.load(src) as p:
        if mode=="select":
            select(p,Path(dest))
        else:
            infer(p,mode,Path(dest))
