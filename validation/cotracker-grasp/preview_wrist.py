"""Side-by-side synchronized views at pre-close and final observation."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
rows=[]
for f in sorted(a.root.glob('*/multiview.npz')):
    with np.load(f) as x:
        rgb=x['rgb'];closure=int(x['motion_start']);cameras=x['cameras']
    actions=json.loads((f.parent/'actions.json').read_text());close=next(z for z in actions if z['tool']=='grip');start=closure-int(close['steps'])
    tiles=[]
    for i in (start,len(rgb)-1):
        for c,cam in enumerate(cameras):
            frame=cv2.resize(cv2.cvtColor(rgb[i,c],cv2.COLOR_RGB2BGR),(320,240))
            canvas=np.full((270,320,3),245,np.uint8);canvas[:240]=frame
            cv2.putText(canvas,f'{f.parent.name} {cam} f{i}',(5,259),cv2.FONT_HERSHEY_SIMPLEX,.4,(10,10,10),1)
            tiles.append(canvas)
    sheet=np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])]);rows.append(sheet)
    cv2.imwrite(str(a.out/f'{f.parent.name}.jpg'),sheet)
    writer=cv2.VideoWriter(str(a.out/f'{f.parent.name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),8,(960,240))
    for i in range(start,len(rgb)):
        writer.write(np.hstack([cv2.resize(cv2.cvtColor(rgb[i,c],cv2.COLOR_RGB2BGR),(320,240)) for c in range(3)]))
    writer.release()
cv2.imwrite(str(a.out/'all-conditions.jpg'),np.vstack(rows))
