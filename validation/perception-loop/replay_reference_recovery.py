"""Replay static-reference association on finished public RGB observations.

Uses the episode's unheld destination and recorded unique SAM associations as
reference inputs. No evaluator state, click annotations, or target dimensions.
This diagnoses recovery conditional on those original instance associations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.dinov2_features import Dinov2Features
from pyrualean.visible_correspondence import VisibleMatcher, measure_visible_feature
from pyrualean.object_state import ObjectState


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not (a.episode/'result.json').exists():
        raise ValueError('Finished episode required')
    events = [json.loads(s) for s in (a.episode/'observation_phases/events.jsonl').read_text().splitlines()]
    prepared = next(e['report'] for e in events if e.get('type') == 'interaction_loop'
                    and e['report']['reason'] == 'prepared')
    packets = {e['packet']['step']: e['packet'] for e in events if e.get('type') == 'paired_measurement'}
    states = {}
    for f in (a.episode/'openvl_visual').glob('visual_history_state*.json'):
        item = json.loads(f.read_text())
        if item.get('relation') == 'returned_action_observation':
            states[item['environment_steps']] = item['value']
    sam = LocalSam3()
    matcher = VisibleMatcher(Dinov2Features(a.assets, device='cuda'))
    memory, rows = ObjectState(), []
    a.out.mkdir(parents=True, exist_ok=True)
    query = prepared['description']['reference']
    for step, packet in sorted(packets.items()):
        state = states[step]
        folder = a.episode/'steps'/f"{state['step']:04d}"
        images = {p.stem: np.asarray(Image.open(p))[..., :3] for p in folder.glob('cam*.png')}
        digest = hashlib.sha256()
        for name, rgb in sorted(images.items()):
            digest.update(name.encode()); digest.update(rgb.tobytes())
        assert digest.hexdigest() == packet['evidence_id'], 'Not the exact observer RGB'
        shown = {f'{arm}_{suffix}': value for arm in ('left','right') for suffix, value in
                 [('arm_joint_state', state[arm]['joints']), ('ee_joint_state', state[arm]['gripper']),
                  ('ee_pose', state[arm]['eef_pos']+state[arm]['eef_quat'])]}
        frames = {}
        for camera in ('cam_head', 'cam_left_wrist'):
            rgb = images[camera]
            view = sight.head_view() if camera == 'cam_head' else sight.wrist_view(shown['left_ee_pose'])
            robot = sight.robot_pixels(view, shown, own='left' if camera == 'cam_left_wrist' else None,
                                       scale=1., between=False)
            masks = [np.asarray(m.mask, bool) for m in sam.segment_all(rgb, text_prompt=query, min_score=.2)
                     if m.found and m.mask is not None and 20 <= m.mask.sum() <= .45*m.mask.size]
            before = packet['association'][camera]['destination']
            assert len(masks) == before['mask_count'], 'SAM candidate count changed'
            previous = memory.reference_view('destination', step, camera)
            old = 0 if before['matched'] and len(masks) == 1 else None
            selected, diag = (old, []) if old is not None else matcher.associate_reference(
                previous, view, rgb, [m & ~robot for m in masks])
            row = dict(step=step, camera=camera, recorded_matched=before['matched'],
                reference_step=previous['step'] if previous else None,
                selected=selected, recovered=selected is not None and old is None, candidates=diag)
            rows.append(row)
            np.savez_compressed(a.out/f'{step}-{camera}.npz', rgb=rgb, masks=np.array(masks), robot=robot)
            if selected is not None:
                frame = dict(view=view, rgb=rgb, mask=masks[selected] & ~robot)
                frames[camera] = frame
                if previous is not None and not np.allclose(previous['view'].pose, view.pose, atol=1e-5):
                    frames['previous:'+camera] = {k: previous[k] for k in ('view','rgb','mask')}
                    frames['previous:'+camera]['reference_camera'] = camera
                memory.retain_view('destination', step, camera, frame, packet['evidence_id'])
            print(json.dumps(row), flush=True)
        measured = measure_visible_feature(matcher, {'kind':'plane'}, [], frames)
        rows[-1]['geometry'] = measured
        report = dict(scope=__doc__, query=query, rows=rows,
                      recovered_views=sum(r['recovered'] for r in rows))
        (a.out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    torch.set_num_threads(3)
    main()
