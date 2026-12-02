"""Replay public grasp commands, with explicit negative-control interventions.

No object truth is used to choose actions. Truth is archived separately for
post-run labeling. Requires an admitted GPU and RoboDojo Isaac Python.
"""
import argparse,json,sys
from pathlib import Path
from isaaclab.app import AppLauncher


def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--multi-view',action='store_true')
    AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a).app
    sys.path[:0]=[str(a.repo/'source/src'),str(a.repo/'validation/failure-replay')]
    import numpy as np
    from replay import make_environment,Motion,pose
    from pyrualean.hosts import robodojo_kinematics as kin,robodojo_sight as sight
    from pycocotools import mask as rle
    calls=[json.loads(x) for x in (a.episode/'calls.jsonl').read_text().splitlines()]
    scored=json.loads((a.episode/'scored.json').read_text())
    label=scored['identity_scoring']['explicit_lifts'][0]['evaluator_instance']
    head=next(c for c in calls if c['tool']=='locate_mask' and c['kwargs'].get('camera')=='cam_head')
    mask=rle.decode(head['kwargs']['mask_rle']).astype(bool)
    a.out.mkdir(parents=True,exist_ok=False)
    env=None
    try:
        env=make_environment(app,'stack_blocks')
        for condition in ('normal','open_gripper_control','release_during_lift'):
            env.reset(seed=[scored['layout']]);env.run_reward();motion=Motion(env)
            rgb=[];joints=[];truth=[];steps=[];actions=[];closure=None
            multi_rgb=[];multi_poses=[];multi_K=[];all_joints=[];openings=[]
            arm='left';record=motion.bridge.step
            def capture():
                obs=motion.bridge.get_obs();step=motion.bridge.get_status()['step']
                if steps and steps[-1]==step:return
                rgb.append(np.array(obs['vision']['cam_head']['color'][...,:3],copy=True))
                joints.append(list(obs['state'][f'{arm}_arm_joint_state']));steps.append(step)
                if a.multi_view:
                    shown=obs['state'];views=[sight.head_view()]
                    for side in ('left','right'):
                        flange=kin.fk(side,shown[f'{side}_arm_joint_state'])
                        views.append(sight.wrist_view([*flange[:3,3],*kin.quat_wxyz(flange[:3,:3])]))
                    multi_rgb.append(np.stack([np.array(obs['vision'][cam]['color'][...,:3],copy=True)
                                              for cam in ('cam_head','cam_left_wrist','cam_right_wrist')]))
                    multi_poses.append(np.stack([v.pose for v in views]))
                    multi_K.append(np.stack([np.array([[v.fx,0,v.cx],[0,v.fy,v.cy],[0,0,1]]) for v in views]))
                    all_joints.append([shown[f'{side}_arm_joint_state'] for side in ('left','right')])
                    openings.append([motion.tools._opening(shown,side) for side in ('left','right')])
                # Isolated evaluator evidence. Never passed to a robot function.
                truth.append(dict(step=step,positions={key:pose(env,key)[0].tolist()
                                                      for key in ('block_0','block_1','block_2')}))
            def stepped(action):
                result=record(action);capture();return result
            motion.bridge.step=stepped;capture();closed=False
            for c in calls:
                if not c.get('env_steps') or c['tool'] not in ('move_pose','grip'):continue
                params=dict(c['kwargs']);arm=params['arm']
                is_close=c['tool']=='grip' and params.get('gripper')==1
                if is_close:
                    if condition=='open_gripper_control':params['gripper']=-1
                    actions.append(motion.execute(c['tool'],params));closure=len(rgb)-1;closed=True;continue
                if closed and c['tool']=='move_pose':
                    if condition=='open_gripper_control':params['gripper']=-1
                    if condition=='release_during_lift':
                        mid=dict(params);mid['xyz']=list(params['xyz']);mid['xyz'][2]-=.030
                        actions.append(motion.execute('move_pose',mid))
                        actions.append(motion.execute('grip',dict(arm=arm,gripper=-1)))
                        params['gripper']=-1
                    actions.append(motion.execute(c['tool'],params));break
                actions.append(motion.execute(c['tool'],params))
            # Hold commands advance physical time for a drop to settle.
            last=dict(params)
            for _ in range(3):actions.append(motion.execute('move_pose',last))
            if closure is None:raise RuntimeError('No explicit closure replayed')
            view=sight.head_view();folder=a.out/condition;folder.mkdir()
            np.savez_compressed(folder/'clip.npz',rgb=np.stack(rgb),joints=np.array(joints),mask=mask,
                K=np.array([[view.fx,0,view.cx],[0,view.fy,view.cy],[0,0,1]]),camera_pose=view.pose,
                top_z=head['summary']['top_z'],motion_start=closure,arm=arm)
            if a.multi_view:
                rr,cc=np.nonzero(mask);xy,valid=view.on_plane(rr,cc,float(head['summary']['top_z']))
                surface=np.c_[xy[valid],np.full(int(valid.sum()),float(head['summary']['top_z']))]
                np.savez_compressed(folder/'multiview.npz',rgb=np.stack(multi_rgb),
                    camera_poses=np.stack(multi_poses),all_joints=np.array(all_joints),openings=np.array(openings),
                    intrinsics=multi_K[0],
                    surface=surface,top_z=head['summary']['top_z'],motion_start=closure,arm=arm,
                    cameras=np.array(['cam_head','cam_left_wrist','cam_right_wrist']))
            (folder/'truth.json').write_text(json.dumps(dict(selected=label,condition=condition,frames=truth,steps=steps)))
            (folder/'actions.json').write_text(json.dumps(actions))
            print(condition,len(rgb),steps[-1],flush=True)
    finally:
        if env is not None:env.close()
        app.close()
if __name__=='__main__':main()
