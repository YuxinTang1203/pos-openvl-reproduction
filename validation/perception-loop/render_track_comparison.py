"""Render recorded tracks against post-exit labels, retaining unknown visibility."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--report', required=True, type=Path)
    p.add_argument('--score', required=True, type=Path)
    p.add_argument('--clip', required=True)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    clip = next(c for c in json.loads((a.dataset/'manifest.json').read_text())['clips'] if c['id']==a.clip)
    inference = next(c for c in json.loads(a.report.read_text())['clips'] if c['id']==a.clip)
    score = next(c for c in json.loads(a.score.read_text())['clips'] if c['id']==a.clip)
    with np.load(a.dataset/clip['packet']) as data:
        rgb = data['video']
    truth = np.asarray(score['expected_xy'])
    visible = np.asarray(score['visibility_proxy'],bool)
    known = score['visibility_known_frames']
    names = ('lk','cotracker3')
    h,w = rgb.shape[1:3]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    video = cv2.VideoWriter(str(a.out.with_suffix('.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),4,(w*2,h+120))
    if not video.isOpened():
        raise RuntimeError('Video writer unavailable')
    for t,frame in enumerate(rgb):
        panels=[]
        for name in names:
            image=np.zeros((h+120,w,3),np.uint8)
            image[120:]=cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
            xy=np.asarray(inference['models'][name]['xy'][t])
            reported=np.asarray(inference['models'][name]['visible'][t],bool)
            error=np.linalg.norm(xy-truth[t],axis=1)
            eligible=reported & visible[t]
            accurate=int(np.sum(eligible & (error<=5)))
            text=f'{name}: {accurate}/{int(visible[t].sum())} within 5px' if known[t] else f'{name}: visibility label unknown'
            cv2.putText(image,text,(12,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(image,f'native frame {clip["native_steps"][t]} | reported {int(reported.sum())}',(12,50),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(image,'Green <=5px; red >5px; gray unscored',(12,76),cv2.FONT_HERSHEY_SIMPLEX,.5,(220,220,220),1,cv2.LINE_AA)
            cv2.putText(image,'Cyan cross: independent material-point label',(12,100),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,220,0),1,cv2.LINE_AA)
            for i,point in enumerate(xy):
                if known[t] and visible[t,i]:
                    expected=tuple(np.rint(truth[t,i]+[0,120]).astype(int))
                    cv2.drawMarker(image,expected,(255,220,0),cv2.MARKER_CROSS,5,1)
                if not reported[i] or not np.isfinite(point).all() or not (0<=point[0]<w and 0<=point[1]<h):
                    continue
                color=(0,210,0) if eligible[i] and error[i]<=5 else (0,0,255) if eligible[i] else (170,170,170)
                cv2.circle(image,tuple(np.rint(point+[0,120]).astype(int)),3,color,1,cv2.LINE_AA)
            panels.append(image)
        combined=np.hstack(panels)
        video.write(combined)
        if t==len(rgb)-1:
            cv2.imwrite(str(a.out.with_suffix('.jpg')),combined)
    video.release()


if __name__=='__main__':
    main()
