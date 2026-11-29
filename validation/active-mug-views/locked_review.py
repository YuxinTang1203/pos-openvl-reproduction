from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from heldout import read
base=Path(__file__).resolve().parent/"heldout-runs"
sheet=Image.new("RGB",(900,9*135),"white");font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",13)
for layout in (2,3,4):
    d=base/f"layout-{layout}";out=d/"locked"
    for i,(shot,plan) in enumerate(zip(read(d/"object-views.json"),read(out/"plan.json"),strict=True)):
        wrist=out/f"wrist-handle-{i}.png"
        for j,mask_path in enumerate([d/f"handle-mask-{i}.png",out/f"head-handle-{i}.png",wrist]):
            if not mask_path.exists():continue
            mask=np.asarray(Image.open(mask_path))>0
            if j==2:
                new=read(d/"locked-views.json")[i]["close"];src=new["cameras"]["cam_right_wrist"];center=None
            else:src=shot["cameras"]["cam_head"];center=plan["center"]
            im=np.array(Image.open(d/src["image"]).convert("RGB"))
            im[mask]=(im[mask]*.35+np.array([0,255,250])*.65).astype(np.uint8)
            im=Image.fromarray(im)
            if center:
                y,x=center;ImageDraw.Draw(im).ellipse((x-5,y-5,x+5,y+5),outline="magenta",width=2)
                im=im.crop((x-120,y-70,x+120,y+70))
            elif mask.any():
                y,x=np.median(np.argwhere(mask),axis=0).astype(int);im=im.crop((x-125,y-75,x+125,y+75))
            im.thumbnail((285,113))
            y=((layout-2)*3+i)*135;x=j*300
            ImageDraw.Draw(sheet).text((x,y),f"{layout}-{i+1}   "+["original head","locked head","wrist reference"][j],fill="black",font=font)
            sheet.paste(im,(x,y+19))
sheet.save(base/"locked-review.png")
