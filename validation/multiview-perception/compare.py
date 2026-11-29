#!/usr/bin/env python3
"""RGB perception comparison on a controlled MuJoCo tabletop with RoboDojo cameras.

The native PyRUA tools receive only rendered RGB and ARX-X5 joint state.
The evaluator alone reads the separate segmentation and metric depth renders.
Joint actions are applied kinematically, without contact or dynamics.
"""
import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts import robodojo_native as native
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts import robodojo_tools as tools
from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean._backend import ToolError
from pyrualean.mast3r_auto_v36 import AutomaticGeometry, digest
from pyrualean.mast3r_geometry import Mast3rMatcher
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
QUERIES = {'cup': 'red cup', 'box': 'red box', 'bottle': 'red bottle', 'handle': 'red U-shaped handle'}
COLORS = ('0.78 0.11 0.08 1', '0.12 0.32 0.71 1')


def model_xml(kind, reverse):
    sections = ['<geom type="box" pos="0 0 .729" size=".63 .48 .036" material="table"/>']
    for index, color in enumerate(COLORS):
        loc = -0.14 if bool(index) == reverse else 0.14
        y = -0.04 if index == 0 else .06
        geoms = []

        def geom(shape, attrs, rgba=color, *, target=True):
            name = f' name="object_{index}_{len(geoms)}"' if target else ''
            geoms.append(f'<geom{name} type="{shape}" rgba="{rgba}" {attrs}/>')

        if kind == 'cup':
            geom('cylinder', 'pos="0 0 .006" size=".041 .006"')
            for angle in np.linspace(0, 2 * np.pi, 28, endpoint=False):
                x, y_wall = .039 * np.array([np.cos(angle), np.sin(angle)])
                geom('box', f'pos="{x} {y_wall} .044" size=".0032 .0052 .038" euler="0 0 {angle}"')
            geom('cylinder', 'pos="0 0 .08" size=".039 .002"')
        elif kind == 'box':
            geom('box', 'pos="0 0 .036" size=".047 .034 .036" euler="0 0 .2"')
            geom('box', 'pos="0 0 .073" size=".047 .034 .003" euler="0 0 .2"', '0.83 .63 .31 1')
        elif kind == 'bottle':
            geom('cylinder', 'pos="0 0 .056" size=".026 .056"')
            geom('ellipsoid', 'pos="0 0 .109" size=".026 .026 .023"')
            geom('cylinder', 'pos="0 0 .139" size=".012 .016"')
            geom('cylinder', 'pos="0 0 .145" size=".015 .008"', '0.78 .75 .65 1')
            geom('cylinder', 'pos="0 0 .060" size=".0262 .017"', '0.88 .76 .48 1')
        else:
            geom('box', 'pos="0 .022 .049" size=".066 .030 .049"', '.53 .48 .39 1', target=False)
            geom('capsule', 'fromto="-.038 -.006 .059 -.038 -.035 .059" size=".009"')
            geom('capsule', 'fromto=".038 -.006 .059 .038 -.035 .059" size=".009"')
            geom('capsule', 'fromto="-.038 -.035 .059 .038 -.035 .059" size=".009"')
        sections.append(f'<body pos="{loc} {y} .765">{"".join(geoms)}</body>')
    cameras = ''.join(f'<camera name="{camera}"/>' for camera in CAMERAS)
    return f'''<mujoco>
      <visual><global offwidth="640" offheight="480"/></visual>
      <asset><texture name="wood" type="2d" builtin="checker" rgb1=".30 .25 .20"
        rgb2=".34 .29 .23" width="256" height="256"/><material name="table" texture="wood" texrepeat="10 10"/></asset>
      <worldbody><light pos="-.4 -.25 1.7" dir=".19 .2 -.9" diffuse=".8 .8 .8"/>
      <light pos=".75 .2 1.5" dir="-.5 -.1 -.9" diffuse=".5 .5 .5"/>
      {cameras}{''.join(sections)}</worldbody>
    </mujoco>'''


class Replay:
    def __init__(self, kind, reverse, *, xml=None):
        self.model = mujoco.MjModel.from_xml_string(xml if xml is not None else model_xml(kind, reverse))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.joints = {arm: [0.] * 6 for arm in kin.ARMS}
        self.native_steps = 0
        self.observation = None
        self.truth = {}
        self.target_geoms = [
            index for index in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, index) or '').startswith('object_0_')
        ]
        self.distractor_geoms = [
            index for index in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, index) or '').startswith('object_1_')
        ]

    def get_status(self):
        return {'step': self.native_steps, 'step_limit': 300}

    def get_obs(self):
        if self.observation is not None:
            return self.observation
        state = {}
        for arm, joints in self.joints.items():
            flange = kin.fk(arm, joints)
            state[f'{arm}_arm_joint_state'] = joints
            state[f'{arm}_ee_joint_state'] = [1.]
            state[f'{arm}_ee_pose'] = [*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])]
        views = [sight.head_view(), *(sight.wrist_view(state[f'{arm}_ee_pose']) for arm in kin.ARMS)]
        for index, view in enumerate(views):
            self.model.cam_pos[index] = view.pos
            self.model.cam_quat[index] = kin.quat_wxyz(view.rot)
            self.model.cam_fovy[index] = math.degrees(2 * math.atan(240 / view.fy))
        mujoco.mj_forward(self.model, self.data)
        vision = {}
        for camera in CAMERAS:
            self.renderer.update_scene(self.data, camera=camera)
            rgb = self.renderer.render().copy()
            vision[camera] = {'color': rgb}
            self.renderer.enable_segmentation_rendering()
            ids = self.renderer.render()[:, :, 0].copy()
            self.renderer.disable_segmentation_rendering()
            self.renderer.enable_depth_rendering()
            depth = self.renderer.render().copy()
            self.renderer.disable_depth_rendering()
            self.truth[camera] = (np.isin(ids, self.target_geoms), np.isin(ids, self.distractor_geoms), depth)
        self.observation = {'vision': vision, 'state': state, 'instruction': 'localize the requested object'}
        return self.observation

    def step(self, action):
        self.native_steps += 1
        for arm in kin.ARMS:
            if f'{arm}_arm_joint_state' in action:
                self.joints[arm] = action[f'{arm}_arm_joint_state'][:6]
        self.observation = None
        return {}, 0., False, {'status': self.get_status()}


class RecordedSegmentation:
    def __init__(self, sam):
        self.sam = sam
        self.masks = {}

    def segment(self, rgb, **options):
        item = self.sam.segment(rgb, **options)
        if item.found and item.mask is not None:
            self.masks[digest(item.mask)] = item.mask
        return item


def label(mask, truth):
    if mask is None:
        return 'unknown'
    overlaps = [int((mask & instance).sum()) for instance in truth[:2]]
    if max(overlaps) <= 0.30 * mask.sum():
        return 'other'
    return ('target', 'distractor')[int(np.argmax(overlaps))]


def point_error(point, pixel, truth):
    if point is None or not truth[0][pixel]:
        return None
    view = sight.head_view()
    depth = truth[2][pixel]
    expected = view.pos + view.rays(*pixel) * depth
    return float(1000 * np.linalg.norm(np.asarray(point) - expected))


def paired_surface_errors(xyz, rc, legacy_points, truth):
    """Score both methods on the same source-image rays where both have support."""
    errors = []
    for point, pixel in zip(xyz, rc, strict=True):
        row, col = (int(v) for v in np.rint(pixel))
        rounded = (row, col)
        baseline = legacy_points.get(rounded)
        if baseline is not None and truth[0][rounded]:
            errors.append([point_error(baseline, rounded, truth), point_error(point, rounded, truth)])
    return errors


def run(scene, sam, matcher, prompt, folder):
    segmenter = RecordedSegmentation(sam)
    toolkit = native.NativeToolkit(scene, segmenter, folder, colour_only=True)
    primitives = toolkit._primitives
    robo = RobodojoOfficialColourRobot(native.NativeBackend(toolkit), primitives='no-vla')
    camera = 'cam_head'
    obs = scene.get_obs()
    rgb = obs['vision'][camera]['color']
    source = segmenter.segment(rgb, text_prompt=prompt)
    if not source.found or source.mask is None:
        return {'source_selection': 'unknown', 'baseline': {}, 'multiview': {}, 'extra_steps': 0}
    source_mask = np.asarray(source.mask, dtype=bool)
    truth = scene.truth[camera]
    import cv2
    pixel = tuple(int(v) for v in np.unravel_index(
        cv2.distanceTransform(source_mask.astype('uint8'), cv2.DIST_L2, 5).argmax(), source_mask.shape
    ))
    selected = label(source_mask, truth)
    baseline = robo.locate(prompt, camera)
    legacy_points = {}
    for region in tools._scene(primitives, obs)['regions']:
        if region['camera'] == camera:
            legacy_points.update(zip(zip(region['rows'], region['cols']), region['points']))
    try:
        baseline_point = robo.back_project(*pixel, camera=camera) if baseline.found else None
    except ToolError:
        baseline_point = None
    baseline_row = {
        'views': baseline.views, 'center_xyz': baseline.center_xyz,
        'point_surface': baseline_point.surface if baseline_point else None,
        'anchor_error_mm': point_error(baseline_point.xyz if baseline_point else None, pixel, truth)
    }

    provider = AutomaticGeometry(matcher)
    primitives.multiview_provider = provider

    def evaluate():
        current = robo.locate(prompt, camera)
        geometry = current.multiview_geometry or {}
        if geometry.get('source_mask_sha256') != digest(source_mask):
            return {'status': 'source_identity_changed', 'anchor_error_mm': None, 'pairs': []}
        pairs = [{**pair, 'target_identity': label(
            segmenter.masks.get(pair.get('target_mask_sha256')), scene.truth[pair['target_camera']]
        )} for pair in geometry.get('pairs', []) if pair.get('accepted_matches')]
        point = None
        surface_errors = []
        if geometry.get('status') == 'measured_visible_surface':
            _, xyz, rc, _ = provider.measure(primitives, scene.get_obs(), camera, source_mask)
            surface_errors = paired_surface_errors(xyz, rc, legacy_points, truth)
            distance = np.linalg.norm(rc - pixel, axis=1)
            if len(distance) and distance.min() <= 3:
                point = xyz[distance.argmin()]
        return {'status': geometry.get('status'), 'views': geometry.get('views'),
                'anchor_error_mm': point_error(point, pixel, truth), 'anchor_returned': point is not None,
                'pairs': pairs, 'paired_surface_error_mm': surface_errors}

    initial = evaluate()
    result = initial
    step_start = scene.native_steps
    if not result.get('anchor_returned') and baseline.center_xyz is not None:
        x, y, z = baseline.center_xyz
        arm = 'left' if x < 0 else 'right'
        motion = robo.move_to([x, y - .035, max(.91, min(z + .16, .99))],
                              arm=arm, pitch=55, yaw=0, roll=0, path='auto')
        if motion.reached:
            result = evaluate()
        if scene.native_steps > step_start:
            robo.home(arm=arm)
    return {'source_selection': selected, 'anchor_rc': pixel, 'baseline': baseline_row,
            'fixed_multiview': initial, 'multiview': result, 'extra_steps': scene.native_steps - step_start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mast3r-repo', required=True)
    parser.add_argument('--mast3r-checkpoint', required=True)
    parser.add_argument('--sam3-checkpoint', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--objects', nargs='+', choices=tuple(QUERIES), default=tuple(QUERIES))
    parser.add_argument('--layouts', nargs='+', type=int, choices=(0, 1), default=(0, 1))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sam = LocalSam3(checkpoint=args.sam3_checkpoint, cuda_device=0)
    matcher = Mast3rMatcher(args.mast3r_repo, args.mast3r_checkpoint, sample_stride=4)
    rows = []
    for kind in args.objects:
        for layout in args.layouts:
            scene = Replay(kind, bool(layout))
            try:
                print(f'Measuring {kind}, layout {layout}', flush=True)
                rows.append({'object': kind, 'layout': layout, **run(
                    scene, sam, matcher, QUERIES[kind], args.out / f'{kind}-{layout}',
                )})
                (args.out / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
            finally:
                scene.renderer.close()


if __name__ == '__main__':
    main()
