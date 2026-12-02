"""Fresh SAM3 segmentation on pre-close RGB, identical seeds for both trackers.

Uses only public RGB, original SAM target prior, calibration, joint measurements
and known open-gripper state. Hidden object poses never enter inference.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from PIL import Image
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts.sam3_local import select_all
from pyrualean.preclose_tracking import seed_current_target,refine_robot_occlusion
from evaluate_samples import evaluate

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--sam-checkpoint',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
import torch
import sam3.model_builder as builder
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
torch.set_num_threads(3)
a.out.mkdir(parents=True,exist_ok=False)
if a.device=='cpu':
    # Upstream eagerly precomputes a CUDA-only positional cache even for CPU.
    # Disable only this cache; forward computes the same sine encoding on CPU.
    # CPU has no CUDA pinned-memory allocator; transfers remain ordinary CPU copies.
    torch.Tensor.pin_memory=lambda self,*args,**kwargs: self
    original_position_encoding=builder._create_position_encoding
    builder._create_position_encoding=lambda precompute_resolution=None: original_position_encoding(None)
    from sam3.model.decoder import TransformerDecoder
    original_coords=TransformerDecoder._get_coords
    TransformerDecoder._get_coords=staticmethod(lambda H,W,device: original_coords(H,W,"cpu"))
model=build_sam3_image_model(device=a.device,checkpoint_path=a.sam_checkpoint,load_from_HF=False,enable_inst_interactivity=False)
processor=Sam3Processor(model,device=a.device,confidence_threshold=0.0)
rows=[]
for packet in sorted(a.root.glob('*/short-clip.npz')):
    with np.load(packet) as x:data={k:x[k] for k in x.files}
    rgb=data['rgb'][0];view=sight.View(data['K'],data['camera_pose'],rgb.shape[:2]);arm=str(data['arm'])
    # This fixed-action fixture never moves the opposite arm and starts it at home.
    state={f'{side}_arm_joint_state': data['joints'][0] if side==arm else np.zeros(6) for side in ('left','right')}
    state.update({f'{side}_ee_joint_state':1.0 for side in ('left','right')})
    geometric=sight.robot_pixels(view,state,scale=1.,between=False)
    robot=geometric
    expected=data['reference_mask'].astype(bool)&~robot
    t=time.perf_counter()
    with torch.inference_mode():
        features=processor.set_image(Image.fromarray(rgb))
        pred=processor.set_text_prompt(prompt='wooden block with light grain texture',state=features)
    candidates=select_all(pred.get('masks'),pred.get('scores'),pred.get('boxes'),.2)
    masks=[m.mask for m in candidates]
    with torch.inference_mode():
        robot_pred=processor.set_text_prompt(prompt='robot gripper',state=features)
    robot_candidates=select_all(robot_pred.get('masks'),robot_pred.get('scores'),robot_pred.get('boxes'),.2)
    robot,robot_source=refine_robot_occlusion(geometric,[m.mask for m in robot_candidates])
    expected=data['reference_mask'].astype(bool)&~robot
    seeds,association=seed_current_target(rgb,masks,expected,robot)
    association.update(robot_source=robot_source,prior_pixels=int(data['reference_mask'].sum()),visible_prior_pixels=int(expected.sum()),geometric_visible_prior_pixels=int((data['reference_mask']&~geometric).sum()),segmentation_seconds=time.perf_counter()-t,input_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
    folder=a.out/packet.parent.name;folder.mkdir()
    np.savez_compressed(folder/'association.npz',rgb=rgb,robot=robot,expected=expected,
                        geometric_robot=geometric,robot_masks=np.array([m.mask for m in robot_candidates],dtype=bool),masks=np.array(masks,dtype=bool) if masks else np.empty((0,*rgb.shape[:2]),bool),
                        seeds=np.empty((0,1,2)) if seeds is None else seeds)
    if seeds is None:
        result=dict(frames=len(data['rgb']),seeds=association['seed_points'] if 'seed_points' in association else 0,
            models={b:dict(status='unknown',reason=association['reason']) for b in ('lk','cotracker3')})
    else:
        # Save the current candidate mask and robot exclusions, never the old prior.
        from pyrualean import sam3_grasp
        clean=[m & ~robot for m in masks];idx,_,_=sam3_grasp.associate(expected,clean)
        np.savez_compressed(folder/'clip.npz',**{k:data[k] for k in ('rgb','joints','K','camera_pose','top_z','motion_start','arm')},mask=clean[idx]&~robot)
        result=evaluate(folder/'clip.npz',a.checkpoint,a.device)
    # Join evaluator label only after perception returns.
    label=next(r['label'] for r in json.loads((a.root/'labels.json').read_text())['samples'] if r['id']==packet.parent.name)
    rows.append(dict(id=packet.parent.name,label=label,association=association,**result))
    (a.out/'comparison.json').write_text(json.dumps(dict(device=a.device,rows=rows),indent=2))
    print(packet.parent.name,association,result['models'],flush=True)
