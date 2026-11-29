"""Cache SAM mug detections from RGB only in each recorded camera."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from infer import ROOT, SCENES
from pyrualean.hosts.sam3_local import LocalSam3
from glob import glob

def key(scene, frame):
    return ROOT/"locked"/"masks"/(scene+"_"+frame.stem+".npz")

if __name__ == "__main__":
    model = LocalSam3(checkpoint=str(ROOT.parents[2]/"assets/sam3.pt"),cuda_device=0)
    for scene,path in SCENES.items():
        if not scene.startswith("hang"): continue
        frames=[path/"home_cam_head.png",*sorted((path/"locked").glob("close*_cam_right_wrist.png")),
                *sorted((path/"locked").glob("check*_cam_right_wrist.png"))]
        for frame in frames:
            dest=key(scene,frame)
            if dest.exists(): continue
            detections=model.segment_all(np.asarray(Image.open(frame).convert("RGB")),text_prompt="mug",min_score=.2)
            dest.parent.mkdir(exist_ok=True)
            np.savez_compressed(dest, **{f"m{i}":s.mask for i,s in enumerate(detections) if s.found})
            print(dest.name,len(detections),flush=True)
