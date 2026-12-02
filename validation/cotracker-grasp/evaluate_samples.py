"""Identical seeds/calibration/decision rule for LK and actual CoTracker3."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
from pyrualean import lift_tracking
from pyrualean.cotracker_tracking import track_clip
from pyrualean.hosts import robodojo_kinematics as kin,robodojo_sight as sight


def evaluate(packet, checkpoint, device):
    with np.load(packet) as p:
        video=p['rgb'];mask=p['mask'];poses=[kin.fk(str(p['arm']),q) for q in p['joints']]
        camera_poses=p['camera_pose'];top=float(p['top_z']);start=int(p['motion_start'])
        if camera_poses.ndim==2:camera_poses=np.repeat(camera_poses[None],len(video),axis=0)
        if len(camera_poses)!=len(video):raise ValueError('Camera/frame alignment mismatch')
        views=[sight.View(p['K'],pose,video.shape[1:3]) for pose in camera_poses]
    gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in video]
    seeds=cv2.goodFeaturesToTrack(gray[0],60,.008,4,mask=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8)))
    results={}
    for backend in ('lk','cotracker3'):
        t=time.perf_counter()
        try:
            if seeds is None or len(seeds)<5:raise ValueError('insufficient_seeds')
            if len(video)>64:raise ValueError('runtime_clip_limit_64')
            kwargs={}
            if backend=='cotracker3':
                tracks,visible=track_clip(video,seeds[:,0],checkpoint=checkpoint,device=device)
                kwargs=dict(tracks=tracks,visibility=visible)
            r=lift_tracking.point_motion(views,gray,poses,seeds,top,motion_start=start,**kwargs)
            r.pop('active_anchor',None)
        except (ValueError,RuntimeError,ImportError,OSError,cv2.error) as exc:
            r=dict(status='unknown',reason=str(exc))
        results[backend]={**r,'seconds':time.perf_counter()-t}
    return dict(frames=len(video),seeds=0 if seeds is None else len(seeds),models=results)


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    labeled=json.loads((a.dataset/'labels.json').read_text());rows=[]
    for s in labeled['samples']:
        r=evaluate(a.dataset/s['packet'],a.checkpoint,a.device)
        # Evaluator labels enter only after inference has returned.
        rows.append(dict(id=s['id'],label=s['label'],**r))
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(dict(device=a.device,rows=rows),indent=2))
        print(s['id'],s['label'],[(b,x['status'],round(x['seconds'],2)) for b,x in r['models'].items()],flush=True)
if __name__=='__main__':main()
