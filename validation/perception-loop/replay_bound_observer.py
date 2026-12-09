"""Replay rejected r14 bound-observer candidate on public RGB, without truth.

Run with the frozen prepared-source-r14 on PYTHONPATH, or apply the archived
spatial-reacquisition-rejected-r14.patch in an isolated copy. The candidate was
removed from current production source after independent accuracy failure.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS
import time

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from pyrualean import sam3_grasp
from pyrualean.active_perception import ActivePerception
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.interaction_observation import FeatureObserver
from pyrualean.interaction_state import InteractionState
from pyrualean.roma_correspondence import RoMaMatcher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert (args.episode/'result.json').exists()
    states = {}
    for path in (args.episode/'openvl_visual').glob('visual_history_state*.json'):
        item = json.loads(path.read_text())
        if item.get('relation') == 'returned_action_observation':
            states[item['environment_steps']] = item['value']
    public = states[args.step]
    calls = [json.loads(l) for l in (args.episode/'calls.jsonl').read_text().splitlines()]
    prepared = next(e['report'] for line in (args.episode/'observation_phases/events.jsonl').read_text().splitlines()
                    if (e:=json.loads(line)).get('type')=='interaction_loop' and e.get('report',{}).get('reason')=='prepared')
    prompt = prepared['target']['query']
    selected = next(c for c in reversed(calls) if c['tool']=='locate_mask'
                    and c['kwargs'].get('source_step')==prepared['binding']['source_step']
                    and c['summary'].get('center_xyz') is not None
                    and np.allclose(c['summary']['center_xyz'],prepared['target']['center_xyz_m']))
    initial_mask = np.asarray(mask_utils.decode(selected['kwargs']['mask_rle']), bool)
    first_view = sight.head_view()
    rr, cc = np.nonzero(initial_mask)
    xy, valid = first_view.on_plane(rr, cc, selected['summary']['top_z'])
    target = sam3_grasp.GraspTarget(prompt, 'cam_head', selected['kwargs']['source_step'],
        tuple(selected['summary']['center_xyz']), selected['summary']['top_z'],
        np.c_[xy[valid],np.full(valid.sum(),selected['summary']['top_z'])], instance_id='recorded-selection')
    shown, vision = {}, {}
    for arm in ('left','right'):
        hand = public[arm]
        shown[arm+'_arm_joint_state'] = hand['joints']
        shown[arm+'_ee_pose'] = hand['eef_pos']+hand['eef_quat']
        shown[arm+'_ee_joint_state'] = hand['gripper']
    for camera in ('cam_head','cam_left_wrist','cam_right_wrist'):
        vision[camera] = dict(color=np.array(Image.open(args.episode/'steps'/f"{public['step']:04d}"/(camera+'.png')).convert('RGB')))
    obs = dict(image_state=shown, vision=vision)
    sam, matcher = LocalSam3(), RoMaMatcher(cropped=None, align_roll=True)
    original = sam3_grasp.spatial_candidate
    results = {}
    for enabled in (False, True):
        active = ActivePerception({})
        primitives = NS(sam3_client=sam, visible_matcher=matcher, instance_geometry=active.objects,
                        env=NS(get_status=lambda:dict(step=args.step)))
        loop = NS(active_perception=active, recovery=NS(perception=NS(primitives=primitives)))
        state = InteractionState('replay','visible surface',{'source_feature':{'kind':'point'}},
                                 {'binding_id':'recorded-selection'},target)
        observer = FeatureObserver(loop)
        observer.snapshot = lambda:(args.step,obs,{c:i['color'] for c,i in vision.items()})
        sam3_grasp.spatial_candidate = original if enabled else lambda *a,**kw:(None,dict(reason='comparison_disabled'))
        started = time.monotonic()
        try:
            packet = observer.measure(state,semantic=False)
        finally:
            sam3_grasp.spatial_candidate = original
        results['spatial_on' if enabled else 'spatial_off'] = dict(packet=packet,seconds=time.monotonic()-started)
        print(enabled,packet['association'],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(dict(scope=__doc__,episode=str(args.episode),step=args.step,
        prompt_source='Recorded prepared instance query, not a later free-text locate request',
        query=prompt,selected_mask_call=selected['index'],results=results),indent=2)+'\n')


if __name__=='__main__':
    main()
