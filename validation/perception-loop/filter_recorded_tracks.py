"""Apply runtime robot-occlusion filtering using public sensor states only."""
import argparse
import json
from pathlib import Path
import numpy as np

from pyrualean.continuous_observation import current_visibility
from pyrualean.hosts import robodojo_tools as tools


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads((args.dataset/'manifest.json').read_text())
    report=json.loads(args.report.read_text())
    for clip,inference in zip(manifest['clips'],report['clips']):
        assert clip['id']==inference['id']
        states={}
        for path in (Path(clip['episode'])/'openvl_visual').glob('visual_history_state*.json'):
            item=json.loads(path.read_text())
            if item.get('relation')=='returned_action_observation':
                states[item['environment_steps']]=item['value']
        inference['robot_filter_known_frames']=[]
        for t,step in enumerate(clip['native_steps']):
            public=states.get(step)
            inference['robot_filter_known_frames'].append(public is not None)
            if public is None:continue
            state={}
            for arm in ('left','right'):
                state[arm+'_arm_joint_state']=public[arm]['joints']
                state[arm+'_ee_pose']=public[arm]['eef_pos']+public[arm]['eef_quat']
                state[arm+'_ee_joint_state']=public[arm]['gripper']
            view=tools._view(clip['camera'],state)
            for model in inference['models'].values():
                rc=np.asarray(model['xy'][t]).reshape(-1,2)[:,::-1]
                keep,checked=current_visibility(view,clip['camera'],state,rc,model['visible'][t])
                assert checked
                model['visible'][t]=keep.tolist()
    report['filter_scope']='Actual public sensor states only. Intermediate frames without archived state are unchanged and excluded from visibility-labelled accuracy.'
    args.out.write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
