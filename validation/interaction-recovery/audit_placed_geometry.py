"""Offline diagnostic replay of archived selected masks; truth is used only for scoring.
Robot joints reconstruct camera calibration. No truth enters the tested estimators.
"""
import json,pathlib,numpy as np,cv2
from pycocotools.mask import decode
from pyrualean.hosts import robodojo_sight as sight,robodojo_kinematics as kin
from pyrualean.placed_geometry import measure_silhouettes
root=pathlib.Path(__file__).resolve().parents[2];out=root/'outputs/placed-audit';out.mkdir(exist_ok=True)
for n in (11,13,14):
 p=root/f'outputs/generic-interaction-loop-r{n}/placement-0/stack_blocks-46/local'
 events=[json.loads(l) for l in (p/'observation_phases/events.jsonl').read_text().splitlines()]
 frames={e['step']:e for e in map(json.loads,(p/'bench/native-feedback-truth.jsonl').read_text().splitlines())}
 reports=[e['report'] for e in events if e.get('type')=='scene_adaptation' and e['report'].get('kind')=='placed_target_height']
 initial=next(e['report']['target_geometry']['center_xyz_m'] for e in events if e.get('type')=='interaction_loop' and e['report']['reason']=='prepared')
 close=next(e['preclose_native_step'] for e in events if e.get('type')=='interaction_perception')
 for ri,r in enumerate(reports[:1]):
  def pose(step):return kin.fk('left',frames[step]['joints']['left'])
  a,b=pose(close),pose(r['release_native_step']);anchor=kin.tcp(b)+b[:3,:3]@a[:3,:3].T@(np.array(initial)-kin.tcp(a))
  observations=[]; features=[]; textures=[]
  for si,s in enumerate(r['sources']):
   step=s['native_step'];state={}
   for arm in kin.ARMS:
    joints=frames[step]['joints'][arm];f=kin.fk(arm,joints);state[f'{arm}_arm_joint_state']=joints;state[f'{arm}_ee_pose']=[*f[:3,3],*kin.quat_wxyz(f[:3,:3])]
   view=sight.head_view() if s['camera']=='cam_head' else sight.wrist_view(state['left_ee_pose'])
   data=json.loads((p/'openvl_visual'/f"{s['binding_id']}.json").read_text());mask=decode({'size':[data['orig_img_h'],data['orig_img_w']],'counts':data['pred_masks'][s['candidate_number']-1]}).astype(bool)
   occluded=sight.robot_pixels(view,state,own='left' if s['camera']=='cam_left_wrist' else None,scale=1.,between=False)
   gray=cv2.imread(str(p/'openvl_visual'/f"{s['frame']}.png"),0); features.append((view,*cv2.SIFT_create().detectAndCompute(gray,mask.astype('uint8')*255)))
   textures.append((view,mask & ~occluded,cv2.cvtColor(cv2.imread(str(p/'openvl_visual'/f"{s['frame']}.png")),cv2.COLOR_BGR2RGB)))
   observations.append((view,mask,occluded));rgb=cv2.imread(str(p/'openvl_visual'/f"{s['frame']}.png"));rgb[mask]=(rgb[mask]*.5+[0,0,127]).astype('uint8');cv2.imwrite(str(out/f'r{n}-{si}.png'),rgb)
  for rad in (.06,.12):
   d={};g=measure_silhouettes(observations,anchor,rad,diagnostics=d);print(n,rad,'anchor',anchor,'geometry',g,'diagnostic',d,'truthscore',frames[r['before_native_step']]['positions']['block_2'])

  from pyrualean.phase_geometry import triangulate_point
  if len(features)==2:
   v,k,d=features[0];w,l,e=features[1];pts=[]
   if d is not None and e is not None:
    for pair in cv2.BFMatcher().knnMatch(d,e,k=2):
     if len(pair)!=2 or pair[0].distance>=.7*pair[1].distance:continue
     m=pair[0]; fit=triangulate_point([v,w],[k[m.queryIdx].pt[::-1],l[m.trainIdx].pt[::-1]],min_ray_angle_deg=5,max_reprojection_px=1.5,max_std_m=.006)
     if fit['status']=='ok':pts.append(fit['xyz_m'])
   print('FEATURES',n,len(pts),np.median(pts,axis=0) if pts else None, np.ptp(pts,axis=0) if pts else None)

  from pyrualean.placed_geometry import measure_textured_plane
  print("PATCH",n,measure_textured_plane(textures))

  from pyrualean.placed_geometry import measure_plane_sweep
  print("SWEEP",n,measure_plane_sweep(textures,anchor[2]+.015))
