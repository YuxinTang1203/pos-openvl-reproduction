"""Measure recorded post-observation RGB with the existing bound instance.

Only public RGB, selected SAM mask, native localization and robot state enter
inference. This replays the skipped FeatureObserver call, not a robot episode.
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from pyrualean import sam3_grasp
from pyrualean.active_perception import ActivePerception
from pyrualean.dinov2_features import Dinov2Features
from pyrualean.hosts import robodojo_tools as tools, robodojo_sight as sight
from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.interaction_observation import FeatureObserver
from pyrualean.interaction_state import InteractionState
from pyrualean.roma_correspondence import RoMaMatcher
from pyrualean.visible_correspondence import VisibleMatcher
from replay_continuous_observation import image_state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--step',type=int,required=True)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--backend',choices=['legacy','roma'],required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); assert (a.episode/'result.json').exists()
    public={}
    for path in (a.episode/'openvl_visual').glob('visual_history_state*.json'):
        d=json.loads(path.read_text())
        initial=(d.get('relation')=='cached_before_action_not_refreshed'
                 and d.get('environment_steps')==0 and d.get('value',{}).get('step')==0)
        if d.get('relation')=='returned_action_observation' or initial:
            public[d['environment_steps']]=d['value']
    events=[json.loads(l) for l in (a.episode/'observation_phases/events.jsonl').read_text().splitlines()]
    prepared=next(e['report'] for e in events if e.get('type')=='interaction_loop'
                  and e.get('report',{}).get('reason')=='prepared')
    calls=[json.loads(l) for l in (a.episode/'calls.jsonl').read_text().splitlines()]
    selected=next(c for c in reversed(calls) if c['tool']=='locate_mask'
        and c['kwargs'].get('source_step')==prepared['binding']['source_step']
        and c['summary'].get('center_xyz') is not None
        and np.allclose(c['summary']['center_xyz'],prepared['target']['center_xyz_m']))
    mask=np.asarray(mask_utils.decode(selected['kwargs']['mask_rle']),bool)
    camera=prepared['binding']['camera'];initial_step=selected['kwargs']['source_step']
    def observation(step):
        state=public[step]
        vision={c:dict(color=np.array(Image.open(a.episode/'steps'/f"{state['step']:04d}"/(c+'.png')).convert('RGB')))
                for c in ('cam_head','cam_left_wrist','cam_right_wrist')}
        return dict(image_state=image_state(state),vision=vision)
    first,current=observation(initial_step),observation(a.step)
    active=ActivePerception({})
    matcher=(RoMaMatcher(cropped=None,align_roll=True) if a.backend=='roma'
             else VisibleMatcher(Dinov2Features(a.assets,device='cuda')))
    primitives=NS(sam3_client=LocalSam3(),visible_matcher=matcher,instance_geometry=active.objects,
                  temporal_tracking=False,env=NS(get_status=lambda:dict(step=initial_step)))
    target=sam3_grasp.bind(primitives,first,camera,mask,prepared['target']['query'],
        selected['summary']['center_xyz'],selected['summary']['top_z'],initial_step)
    target=replace(target,instance_id='recorded-selection')
    primitives.env.get_status=lambda:dict(step=a.step)
    view=tools._view(camera,first['image_state'])
    robot=sight.robot_pixels(view,first['image_state'],own=tools._WRISTS.get(camera),scale=1.,between=False)
    active.objects.retain_view(target.instance_id,initial_step,camera,
        dict(view=view,rgb=first['vision'][camera]['color'],mask=mask & ~robot),'recorded-selection')
    loop=NS(active_perception=active,recovery=NS(perception=NS(primitives=primitives)))
    state=InteractionState('replay',prepared['instruction'],prepared['description'],prepared['binding'],target)
    observer=FeatureObserver(loop)
    observer.snapshot=lambda:(a.step,current,{c:v['color'] for c,v in current['vision'].items()})
    started=time.monotonic();packet=observer.measure(state,semantic=False)
    result=dict(scope=__doc__,episode=str(a.episode),step=a.step,selected_mask_call=selected['index'],
        query=target.query,results={a.backend:dict(packet=packet,seconds=time.monotonic()-started)})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(a.backend,packet['association'],packet['quality'],flush=True)


if __name__=='__main__':main()
