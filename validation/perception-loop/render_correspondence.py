"""Render accepted pixel matches, colored only by independent offline scoring."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--reports',type=Path,nargs='+',required=True)
    p.add_argument('--score',type=Path,required=True)
    p.add_argument('--case',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    case=next(c for c in json.loads((a.dataset/'manifest.json').read_text())['cases'] if c['id']==a.case)
    packet=np.load(a.dataset/case['packet'])
    images=[cv2.cvtColor(packet['rgb_'+s],cv2.COLOR_RGB2BGR) for s in ('a','b')]
    scores=json.loads(a.score.read_text())['models']
    tiles=[];rejections={}
    for path in a.reports:
        report=json.loads(path.read_text())
        row=next(c for c in report['cases'] if c['id']==a.case)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        scored=next(c for m in scores if m['report_sha256']==digest for c in m['cases'] if c['id']==a.case)
        canvas=np.hstack(images)
        canvas=cv2.copyMakeBorder(canvas,55,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
        for fit,truth in zip(row['fits'],scored['points']):
            if fit['status']!='ok': continue
            color=(70,220,70) if truth['eligible'] and truth['error_mm']<=5 else (50,80,240)
            src=np.rint(fit['source_rc'][::-1]).astype(int)+[0,55]
            dst=np.rint(fit['target_rc'][::-1]).astype(int)+[images[0].shape[1],55]
            cv2.line(canvas,tuple(src),tuple(dst),color,1,cv2.LINE_AA)
            cv2.circle(canvas,tuple(src),3,color,-1);cv2.circle(canvas,tuple(dst),3,color,-1)
        summary=scored['summary']
        text=f"{path.stem} | accepted {summary['accepted_all']} | <=5mm {summary['correct_5mm']} | {row['seconds']:.2f}s"
        cv2.putText(canvas,text,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
        cv2.putText(canvas,'Green: correct within 5mm. Red: larger error or not independently visible.',(12,45),cv2.FONT_HERSHEY_SIMPLEX,.45,(220,220,220),1)
        tiles.append(canvas)
        rejections[path.stem]={c['id']:dict(Counter(f.get('reason') or f['status'] for f in c['fits'])) for c in report['cases']}
    cv2.imwrite(str(a.out),np.vstack(tiles))
    a.out.with_suffix('.failures.json').write_text(json.dumps(rejections,indent=2)+'\n')


if __name__=='__main__':
    main()
