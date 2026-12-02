"""Advisory grasp tracking over original SAM3 masks and native RGB frames."""
from collections import deque
from dataclasses import dataclass
import copy
from functools import wraps
import json
from time import perf_counter

import cv2
import numpy as np

from .cotracker_tracking import track_clip
from .fusion_motion import associate, expected_region, point_motion
from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools


CLIP_FRAMES = 64
MAX_REPORTS = 12


@dataclass(frozen=True)
class Target:
    frame: int
    camera: str
    query: str | None
    center: tuple
    top_z: float
    mask: np.ndarray


@dataclass
class Window:
    target: Target
    preclose: int
    settled: int
    pose: np.ndarray


class TrackerEvidence:
    def __init__(self, toolkit, path, use_dino):
        self.toolkit = toolkit
        self.path = path
        self.use_dino = use_dino
        self.frame = 0
        self.frames = deque(maxlen=CLIP_FRAMES)
        self.targets = deque(maxlen=6)
        self.pending = {}
        self.reports = []
        self.count = 0
        self.dino_attempts = 0
        self.log(dict(event='enabled', backbone='CoTracker3', dinov2=use_dino))

    def log(self, row):
        try:
            with self.path.open('a') as stream:
                stream.write(json.dumps(row) + '\n')
        except OSError:
            # Receipt persistence is optional to the original tool call.
            pass

    def capture(self, obs):
        if not self.targets and not self.pending:
            return
        state = copy.deepcopy(tools._shown(obs))
        images = {}
        for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            color = (tools._camera(obs, camera) or {}).get('color')
            if color is not None:
                images[camera] = np.array(np.asarray(color)[..., :3], dtype=np.uint8, copy=True)
        if images:
            sample = (self.frame, state, images)
            if self.frames and self.frames[-1][0] == self.frame:
                self.frames[-1] = sample
            else:
                self.frames.append(sample)

    def localize(self, obs, camera, mask, measurement, query):
        center, top = measurement.get('center_xyz'), measurement.get('top_z')
        if center is None or top is None or measurement.get('views', 0) < 2:
            return
        state = tools._shown(obs)
        view = tools._view(camera, state)
        if view is None or view.shape != mask.shape:
            return
        robot = sight.robot_pixels(view, state, own=tools._WRISTS.get(camera), scale=1., between=False)
        surface = np.asarray(mask, dtype=bool) & ~robot
        if surface.sum() < 20:
            return
        self.targets = deque((t for t in self.targets if np.linalg.norm(np.subtract(t.center, center)) >= .025), maxlen=6)
        self.targets.append(Target(self.frame, camera, query, tuple(center), float(top), surface))
        self.capture(obs)

    def select(self, obs, arm):
        state = tools._shown(obs)
        hand = kin.tcp(kin.fk(arm, tools._joints(state, arm)))
        ranked = sorted(((float(np.linalg.norm(np.subtract(t.center, hand))), t) for t in self.targets
                         if self.frame - t.frame < CLIP_FRAMES - 2), key=lambda pair: pair[0])
        if not ranked or ranked[0][0] > .085:
            return None
        if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .018:
            return None
        return ranked[0][1]

    def report(self, arm, window, outcome):
        self.count += 1
        receipt = dict(event='lift_verification', arm=arm, camera=window.target.camera,
            localized_xyz_m=window.target.center, source_query=window.target.query,
            source_frame=window.target.frame, closure_frame=window.settled, delivery_frame=self.frame,
            **outcome)
        self.log(receipt)
        # The original result remains intact. In particular, no receipt changes
        # any primitive's success flags or represents a placement/task verdict.
        self.reports.append(receipt)

    def after_native(self, name, args, payload, start_frame, target):
        arm, command = args.get('arm'), args.get('gripper')
        if name == 'home':
            self.pending.clear()
            return
        if name not in ('grip', 'move_pose') or arm not in kin.ARMS or self.frame == start_frame:
            return
        if command == -1:
            self.pending.pop(arm, None)
            return
        if name == 'grip' and command == 1:
            self.pending.pop(arm, None)
            if target is None:
                self.log(dict(event='no_bound_mask_at_close', frame=start_frame, arm=arm))
                return
            state = tools._shown(self.toolkit._primitives._last_obs)
            pose = kin.fk(arm, tools._joints(state, arm))
            self.pending[arm] = Window(target, start_frame, self.frame, pose)
            self.targets = deque((t for t in self.targets if t is not target), maxlen=6)
            self.log(dict(event='bound_close', arm=arm, source_frame=target.frame,
                          settled_frame=self.frame, native_holding=payload.get('holding')))
            return
        if name != 'move_pose' or arm not in self.pending or self.count >= MAX_REPORTS:
            return
        window = self.pending[arm]
        after = [sample for sample in self.frames if sample[0] > window.settled]
        start_z = kin.tcp(window.pose)[2]
        end = next((sample for sample in after
                    if kin.tcp(kin.fk(arm, tools._joints(sample[1], arm)))[2] - start_z >= .035), None)
        if end is None:
            if self.frame - window.settled >= CLIP_FRAMES:
                self.pending.pop(arm, None)
            return
        self.pending.pop(arm)
        self.report(arm, window, self.measure(arm, window, end[0]))

    def measure(self, arm, window, end_frame):
        target = window.target
        frames = {sample[0]: sample for sample in self.frames}
        first = frames.get(target.frame)
        if first is None:
            return dict(status='unknown', reason='source_frame_expired', measured_frame=end_frame)
        preclose = frames.get(window.preclose)
        cameras = tuple(dict.fromkeys((f'cam_{arm}_wrist', target.camera, 'cam_head')))
        segments = self.current_seeds(first, preclose, target, cameras) if preclose else []
        if segments:
            _, camera, seeds = max(segments, key=lambda row: row[0])
            outcome = self.track(arm, window, frames, camera, window.preclose, end_frame, seeds)
            outcome['seed_source'] = 'current_sam3_association'
        else:
            seeds = self.corners(first[2][target.camera], target.mask)
            outcome = self.track(arm, window, frames, target.camera, target.frame, end_frame, seeds)
            outcome['seed_source'] = 'original_sam3_mask'
        if self.use_dino and outcome['status'] == 'unknown' and self.dino_attempts < 6:
            self.dino_attempts += 1
            from .fusion_dino_reseed import reseed
            diagnostics = []
            for camera in cameras[:2]:
                if preclose is None or camera not in preclose[2]:
                    continue
                try:
                    seeds, attempt_log = reseed(first, preclose, target, camera)
                    attempt_log['camera'] = camera
                    diagnostics.append(attempt_log)
                    if seeds is not None:
                        attempt = self.track(arm, window, frames, camera, window.preclose, end_frame, seeds)
                        attempt_log['tracking_status'] = attempt['status']
                        if attempt['status'] != 'unknown':
                            outcome = dict(**attempt, seed_source='dinov2_reassociation')
                            break
                except (OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
                    diagnostics.append(dict(reason='dinov2_unavailable', error=type(exc).__name__, camera=camera))
            outcome['dinov2'] = diagnostics
        return dict(**outcome, measured_frame=end_frame)

    @staticmethod
    def corners(rgb, mask):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8))
        return cv2.goodFeaturesToTrack(gray, 60, .008, 3, mask=interior)

    def current_seeds(self, source, preclose, target, cameras):
        if self.toolkit is None:
            return []
        sam = self.toolkit._primitives.sam3_client
        ref_view = tools._view(target.camera, source[1])
        if ref_view is None:
            return []
        rows, cols = np.nonzero(target.mask)
        xy, valid = ref_view.on_plane(rows, cols, target.top_z)
        surface = np.c_[xy[valid], np.full(valid.sum(), target.top_z)]
        found = []
        for camera in cameras:
            rgb = preclose[2].get(camera)
            view = tools._view(camera, preclose[1])
            if rgb is None or view is None or len(surface) < 20:
                continue
            robot = sight.robot_pixels(view, preclose[1], own=tools._WRISTS.get(camera), scale=1., between=False)
            expected = expected_region(view, surface, robot)
            if expected is None:
                continue
            try:
                if target.query:
                    proposals = sam.segment_all(rgb, text_prompt=target.query, min_score=.2)
                else:
                    points = np.argwhere(expected)
                    pixel = points[np.argmin(np.linalg.norm(points - np.median(points, axis=0), axis=1))]
                    proposals = [sam.segment(rgb, point=pixel.tolist(), min_score=.2)]
            except (OSError, RuntimeError, ValueError, cv2.error):
                continue
            masks = [np.asarray(p.mask, dtype=bool) & ~robot for p in proposals if p.found and p.mask is not None
                     and p.mask.shape == view.shape and 20 <= np.count_nonzero(p.mask) <= .45 * p.mask.size]
            index, _, overlap = associate(expected, masks)
            if index is not None and overlap >= (.40 if target.query else .55):
                seeds = self.corners(rgb, masks[index])
                if seeds is not None and len(seeds) >= 5:
                    found.append((len(seeds), camera, seeds))
        return found

    def track(self, arm, window, frames, camera, first, last, seeds):
        if seeds is None or len(seeds) < 5:
            return dict(status='unknown', reason='insufficient_seed_points')
        samples = [frames.get(frame) for frame in range(first, last + 1)]
        if not 3 <= len(samples) <= CLIP_FRAMES or any(s is None or camera not in s[2] for s in samples):
            return dict(status='unknown', reason='incomplete_rgb_clip')
        views = [tools._view(camera, s[1]) for s in samples]
        if any(view is None for view in views):
            return dict(status='unknown', reason='missing_camera_pose')
        poses = [kin.fk(arm, tools._joints(s[1], arm)) for s in samples]
        video = np.stack([s[2][camera] for s in samples])
        started = perf_counter()
        try:
            tracks, visible = track_clip(video, seeds[:, 0])
            evidence = point_motion(views, video, poses, seeds, window.target.top_z,
                                    motion_start=window.settled - first, tracks=tracks, visibility=visible)
        except (OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
            return dict(status='unknown', reason='tracking_unavailable', error=type(exc).__name__,
                        tracking_seconds=perf_counter() - started)
        return dict(status=evidence['status'], seed_points=evidence['seed_points'],
                    surviving_points=evidence['surviving_points'], checkpoints=evidence['checkpoints'][-2:],
                    tracking_seconds=perf_counter() - started, seed_frame=first, seed_camera=camera)


def install(kit, harness, use_dino=False):
    toolkit = kit.robo._backend.toolkit
    primitives = toolkit._primitives
    observer = TrackerEvidence(toolkit, kit.workspace.parent / 'tracking-evidence.jsonl', use_dino)
    primitives.fusion_tracking_observer = observer
    if not getattr(tools._act, 'fusion_tracking', False):
        original_act = tools._act
        original_locate = tools._locate_mask_result

        @wraps(original_act)
        def act(primitives, *args, **kwargs):
            result = original_act(primitives, *args, **kwargs)
            shadow = getattr(primitives, 'fusion_tracking_observer', None)
            if shadow is not None:
                shadow.frame += 1
                try:
                    shadow.capture(primitives._last_obs)
                except (ValueError, TypeError, KeyError, IndexError, cv2.error):
                    pass  # Kept as a missing frame, which prevents a motion claim.
            return result

        @wraps(original_locate)
        def locate(primitives, obs, camera, mask, **kwargs):
            result = original_locate(primitives, obs, camera, mask, **kwargs)
            shadow = getattr(primitives, 'fusion_tracking_observer', None)
            if shadow is not None:
                try:
                    shadow.localize(obs, camera, mask, result, kwargs.get('text_prompt'))
                except (ValueError, TypeError, KeyError, IndexError, cv2.error):
                    pass
            return result

        act.fusion_tracking = True
        tools._act, tools._locate_mask_result = act, locate

    execute = toolkit.execute_tool

    @wraps(execute)
    def observed(name, args):
        values = args or {}
        start = observer.frame
        target = None
        if name == 'grip' and values.get('gripper') == 1 and values.get('arm') in kin.ARMS:
            try:
                target = observer.select(primitives._last_obs, values['arm'])
            except (ValueError, TypeError, KeyError, IndexError):
                pass
        result = execute(name, args)
        try:
            observer.after_native(name, values, (result.get('log') or {}).get('result') or {}, start, target)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, cv2.error) as exc:
            observer.log(dict(event='observation_error', frame=start, error=type(exc).__name__))
        return result

    toolkit.execute_tool = observed
    after_tool = harness.after_tool

    @wraps(after_tool)
    def deliver(name, result, records):
        if name == 'python' and observer.reports and isinstance(result.result, dict):
            result.result['grasp_motion_evidence'] = {
                'reports': observer.reports[-3:], 'current_frame': observer.frame,
                'scope': 'Advisory RGB evidence of the previously localized surface during this lift. '
                         'Unknown is inconclusive. It does not measure current placement or task success.',
            }
            observer.log(dict(event='delivered', frame=observer.frame,
                              reports=len(observer.reports[-3:])))
            observer.reports.clear()
        return after_tool(name, result, records)

    harness.after_tool = deliver
