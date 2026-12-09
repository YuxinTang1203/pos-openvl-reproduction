"""Offline projection audit of finished episodes; never imported by the policy.

Use recorded RGB hashes to identify the exact feature-observer inputs. Evaluator
positions are used only to draw diagnostic overlays, not to repair observations.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pyrualean.hosts import robodojo_kinematics as kin, robodojo_sight as sight


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit(episode, out):
    # Refuse an unfinished episode: evaluator truth must remain offline.
    if not (episode / 'result.json').exists():
        raise ValueError('A completed episode result is required')
    packets = [e['packet'] for e in records(episode / 'observation_phases/events.jsonl')
               if e['type'] == 'paired_measurement' and e['packet'].get('evidence_id')]
    truth = {r['step']: r for r in records(episode / 'bench/native-feedback-truth.jsonl')}
    states = {}
    for file in (episode / 'openvl_visual').glob('visual_history_state*.json'):
        e = json.loads(file.read_text())
        if e.get('relation') == 'returned_action_observation':
            states[e['environment_steps']] = e['value']
    frames = {}
    for folder in (episode / 'steps').iterdir():
        digest = hashlib.sha256()
        for file in sorted(folder.glob('cam*.png')):
            digest.update(file.stem.encode())
            digest.update(np.asarray(Image.open(file))[..., :3].tobytes())
        frames[digest.hexdigest()] = folder
    out.mkdir(parents=True, exist_ok=True)
    report = dict(scope='offline audit; RGB + recorded state + post-exit evaluator positions',
                  coordinate_convention=dict(world_units='metres', quaternion='wxyz',
                      camera_axes='x right, y up, optical -z', pixels='original-image row,col',
                      camera_pose='T_world_eef @ T_eef_camera; never substitute TCP position'),
                  limitations=['Projected object centers are not visible surface correspondences.',
                               'Overlays can reveal gross frame errors, not certify subpixel calibration.',
                               'Small triangulation reprojection error does not establish a correct match.'],
                  frames=[])
    for packet in packets:
        step = packet['step']
        row = dict(native_step=step, exact_rgb_hash_match=packet['evidence_id'] in frames)
        report['frames'].append(row)
        if not row['exact_rgb_hash_match'] or step not in states or step not in truth:
            continue
        state, physical = states[step], truth[step]
        row['recorded_step'] = state['step']
        row['eef_vs_fk_position_mm'] = {arm: float(1000 * np.linalg.norm(
            kin.fk(arm, physical['joints'][arm])[:3, 3] - state[arm]['eef_pos']))
            for arm in ('left', 'right')}
        views = {'cam_head': sight.head_view(), **{
            f'cam_{arm}_wrist': sight.wrist_view(state[arm]['eef_pos'] + state[arm]['eef_quat'])
            for arm in ('left', 'right')}}
        row['projected_evaluator_centers_rc'] = {}
        row['accepted_matches'] = []
        panels = []
        for name, view in views.items():
            rgb = Image.open(frames[packet['evidence_id']] / f'{name}.png').convert('RGB')
            panel = Image.new('RGB', (640, 510), 'white')
            panel.paste(rgb, (0, 30))
            draw = ImageDraw.Draw(panel)
            draw.text((8, 7), f'step {step} | {name} | cyan: offline centers; magenta: accepted pixels', fill='black')
            row['projected_evaluator_centers_rc'][name] = {}
            for label, xyz in physical['positions'].items():
                r, c, depth = (float(x) for x in view.project(xyz))
                if depth <= 0 or not (0 <= r < 480 and 0 <= c < 640):
                    continue
                row['projected_evaluator_centers_rc'][name][label] = [r, c]
                draw.line((c-5, r+30, c+5, r+30), fill='cyan', width=2)
                draw.line((c, r+25, c, r+35), fill='cyan', width=2)
                draw.text((c+6, r+30), label, fill='cyan')
            for role in ('source', 'destination', 'grasp'):
                for match in packet.get(role, {}).get('constraints', []):
                    if match.get('status') != 'ok' or name not in match.get('cameras', []):
                        continue
                    index = match['cameras'].index(name)
                    r, c = match['source_rc'] if index == 0 else match['target_rc']
                    draw.ellipse((c-5, r+25, c+5, r+35), outline='magenta', width=2)
                    if index == 0:
                        row['accepted_matches'].append(dict(role=role, xyz_m=match['xyz_m'],
                            cameras=match['cameras'], source_rc=match['source_rc'], target_rc=match['target_rc'],
                            reprojection_error_px=match['diagnostics']['reprojection_error_px'],
                            relative_to_calibrated_table_mm=1000*(match['xyz_m'][2]-kin.TABLE_Z)))
            panels.append(panel)
        sheet = Image.new('RGB', (1280, 1020), 'white')
        for i, panel in enumerate(panels):
            sheet.paste(panel, (640*(i % 2), 510*(i // 2)))
        filename = f'projection-{step:04d}.png'
        sheet.save(out / filename)
        row['overlay'] = filename
    (out / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    audit(args.episode, args.out)
