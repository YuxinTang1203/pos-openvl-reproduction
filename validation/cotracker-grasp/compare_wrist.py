"""Synchronized head/wrist diagnostic; choose views using pre-close evidence only."""
import argparse,hashlib,json,time
from pathlib import Path
import cv2,numpy as np
from pyrualean import sam3_grasp
from pyrualean.preclose_tracking import seed_current_target
from pyrualean.hosts import robodojo_kinematics as kin,robodojo_sight as sight
from pyrualean.hosts.sam3_local import LocalSam3
from evaluate_samples import evaluate

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--sam-checkpoint',required=True);p.add_argument('--checkpoint',required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);sam=LocalSam3(a.sam_checkpoint,cuda_device=0);rows=[]
for source in sorted(a.root.glob('*/multiview.npz')):
    name=source.parent.name
    with np.load(source) as x:data={k:x[k] for k in x.files}
    actions=json.loads((source.parent/'actions.json').read_text());close=next(x for x in actions if x['tool']=='grip')
    end_close=int(data['motion_start']);start=end_close-int(close['steps']);arm=str(data['arm'])
    state={}
    for side,j in zip(('left','right'),data['all_joints'][start],strict=True):
        f=kin.fk(side,j)
        state.update({f'{side}_arm_joint_state':j,f'{side}_ee_joint_state':float(data['openings'][start,('left','right').index(side)]),
                      f'{side}_ee_pose':[*f[:3,3],*kin.quat_wxyz(f[:3,:3])]})
    by_camera=[]
    for c,camera in enumerate(data['cameras']):
        camera=str(camera);video=data['rgb'][start:,c];poses=data['camera_poses'][start:,c];K=data['intrinsics'][c]
        view=sight.View(K,poses[0],video.shape[1:3]);own=None if camera=='cam_head' else camera[4:-6]
        robot=sight.robot_pixels(view,state,own=own,scale=1.,between=False)
        expected=sam3_grasp.projected_mask(view,data['surface'])
        if expected is None:expected=np.zeros(video.shape[1:3],bool)
        visible_expected=expected&~robot
        t=time.perf_counter();candidates=sam.segment_all(video[0],text_prompt='wooden block with light grain texture',min_score=.2)
        masks=[x.mask for x in candidates if x.found and x.mask is not None and 20<=x.mask.sum()<=.45*x.mask.size]
        seeds,gate=seed_current_target(video[0],masks,visible_expected,robot)
        gate.update(expected_pixels=int(expected.sum()),visible_expected_pixels=int(visible_expected.sum()),
                    segmentation_s=time.perf_counter()-t,camera=camera)
        folder=a.out/name/camera;folder.mkdir(parents=True)
        np.savez_compressed(folder/'association.npz',rgb=video[0],robot=robot,expected=visible_expected,
                            masks=np.array(masks,dtype=bool) if masks else np.empty((0,*video.shape[1:3]),bool),
                            seeds=np.empty((0,1,2)) if seeds is None else seeds)
        clean=[m&~robot for m in masks];idx,_,_=sam3_grasp.associate(visible_expected,clean)
        if seeds is None:
            models={b:dict(status='unknown',reason=gate['reason'],tracker_invoked=False) for b in ('lk','cotracker3')}
        else:
            packet=folder/'clip.npz'
            np.savez_compressed(packet,rgb=video,joints=data['all_joints'][start:,('left','right').index(arm)],
                camera_pose=poses,K=K,mask=clean[idx],top_z=data['top_z'],motion_start=end_close-start,arm=arm)
            models=evaluate(packet,a.checkpoint,'cuda')['models']
            for result in models.values():result['tracker_invoked']=True
        by_camera.append(dict(camera=camera,gate=gate,models=models,
            rgb_sha256=hashlib.sha256(video[0].tobytes()).hexdigest()))
        print(name,camera,gate,{b:r['status'] for b,r in models.items()},flush=True)
    # This view selection has no access to labels, tracking outcome or future visibility.
    eligible=[r for r in by_camera if r['gate'].get('seed_points',0)>=5]
    chosen=max(eligible,key=lambda r:r['gate']['seed_points'])['camera'] if eligible else None
    label=next(r['label'] for r in json.loads((a.root/'labels.json').read_text())['samples'] if r['id']==name)
    rows.append(dict(id=name,label=label,selected_camera=chosen,views=by_camera))
    (a.out/'comparison.json').write_text(json.dumps(dict(rows=rows,selection='maximum pre-close seed count among uniquely associated views',
        scope='Fixed-action simulation diagnostic, not PoS online A/B.'),indent=2))
