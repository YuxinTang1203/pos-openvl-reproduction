"""Render a compact contact sheet and RGB preview for each captured condition."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
labels=json.loads((a.root/'labels.json').read_text());rows=[]
for sample in labels['samples']:
    packet=a.root/sample['packet']
    with np.load(packet) as x:
        video=x['rgb'];reference=int(x['motion_start']);mask=x['mask']
    h,w=video.shape[1:3];path=a.out/f"{sample['id']}.mp4"
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),8,(w,h))
    for im in video:writer.write(cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
    writer.release()
    rr,cc=np.nonzero(mask);cx,cy=int(np.median(cc)),int(np.median(rr))
    tiles=[]
    for i in (0,reference,min(len(video)-1,reference+2),len(video)-1):
        bgr=cv2.cvtColor(video[i],cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr,(max(0,cx-45),max(0,cy-60)),(min(w-1,cx+45),min(h-1,cy+40)),(0,220,255),1)
        thumb=cv2.resize(bgr,(320,240));canvas=np.full((275,320,3),245,np.uint8);canvas[:240]=thumb
        cv2.putText(canvas,f"{sample['id']} f{i}",(5,263),cv2.FONT_HERSHEY_SIMPLEX,.42,(30,30,30),1)
        tiles.append(canvas)
    rows.append(np.hstack(tiles))
cv2.imwrite(str(a.out/'contact-sheet.jpg'),np.vstack(rows))
