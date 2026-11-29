"""Contact sheet for checking target identity and selected handle pixels."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from heldout import read
base=Path(__file__).resolve().parent/"heldout-runs"
queries=read(base/"queries.json")
groups=[]
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
for key in queries:
    d=base/f"layout-{key}"
    home=read(d/"home.json")["home"]
    items=[]
    for i,(row,one,two) in enumerate(zip(read(d/"final.json"),read(d/"object-views.json"),read(d/"handle-views.json"),strict=True)):
        source=one or home
        target=two or source
        panel=Image.new("RGB",(510,190),"white")
        draw=ImageDraw.Draw(panel)
        draw.text((4,2),f"{key} / {i+1}   {'retry' if two else 'first view'}   {'3D' if row['best'] else 'no 3D'}",font=font,fill="black")
        for j,(s,c) in enumerate([(source,"cam_head"),(target,"cam_right_wrist")]):
            im=Image.open(d/s["cameras"][c]["image"]).convert("RGB")
            if row["best"]:
                p=row["best"]["source_rc"] if j==0 else row["best"]["forward"]["rc"]
                y,x=p
                ImageDraw.Draw(im).ellipse((x-4,y-4,x+4,y+4),outline="magenta",width=2)
                patch=im.crop((int(x)-52,int(y)-43,int(x)+52,int(y)+43))
            elif j==0 and row["center"]:
                y,x=row["center"];patch=im.crop((x-78,y-62,x+78,y+62))
            else:
                patch=im
            patch.thumbnail((245,160))
            if patch.width<200: patch=patch.resize((patch.width*2,patch.height*2))
            panel.paste(patch,(j*255,25))
        items.append(panel)
    groups.extend(items)
sheet=Image.new("RGB",(1020,((len(groups)+1)//2)*190),"white")
for i,panel in enumerate(groups): sheet.paste(panel,((i%2)*510,(i//2)*190))
sheet.save(base/"target-review.png")
