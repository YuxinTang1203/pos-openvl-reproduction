"""Active RGB before contact and reachable continuations after a staging grasp."""
from dataclasses import replace

import numpy as np

from . import sam3_grasp
from .contact_features import candidate_mating_poses
from .feature_alignment import feature_goal
from .hosts import robodojo_kinematics as kin, robodojo_sight as sight, robodojo_tools as tools
from .placed_geometry import measure_silhouettes, measure_textured_plane, measure_plane_sweep, measure_contact_patch
from .precision_execution import close_approach, select_wrist_pose


def other(arm):
    return "left" if arm == "right" else "right"


def pose(xyz, rotation):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, xyz
    return matrix


def regrasp_goal(goal, old_contact, new_contact):
    """Preserve the intended object transform when changing grasp on a stationary object."""
    return goal @ np.linalg.solve(old_contact, new_contact)


class SceneAdaptation:
    def __init__(self, recovery):
        self.recovery = recovery
        self.robo = recovery.robo
        self.perception = recovery.perception
        self.primitives = self.perception.primitives
        self.adapter = recovery.kit.evidence_adapter
        self.grip = self.robo.set_gripper
        self.view_attempts = set()
        self.stage_attempts = set()
        self.released = {}
        self.placed_sessions = {}
        self.next_operations = {}
        self.contact_regions = {}
        self.operation_requests = set()
        if recovery.operation_assistance:
            self.perception.recover_localization = self.reobserve_selected_mask

    def reobserve_selected_mask(self, query, obs, camera, mask):
        """Reveal a selected fixed-camera region when no metric anchor exists.

        Candidate motion is scored by predicted robot occlusion of that SAME
        pixel region. It does not invent a table height or a 3D contact point.
        """
        if camera != 'cam_head' or len(self.view_attempts) >= 4 or self.spare() < 48:
            return None
        view = tools._view(camera, tools._shown(obs))
        shown, state = tools._shown(obs), self.robo.state()
        before = sight.robot_pixels(view, shown, scale=1., between=False)
        initial_visibility = np.count_nonzero(mask & ~before) / max(1, mask.sum())
        options = []
        for arm in kin.ARMS:
            hand = state.arm(arm)
            if hand.gripper < .90:
                continue
            rotation = kin.rot_from_quat(hand.eef_quat)
            for offset in ([0,0,.08],[-.08,0,.06],[.08,0,.06],[0,-.08,.06],[0,.08,.06]):
                goal = pose(np.asarray(hand.tcp_pos)+offset, rotation)
                planned = self.plan(arm, hand.joints, (goal,), state)
                if planned is None:
                    continue
                joints, cost = planned
                simulated = {**shown, f'{arm}_arm_joint_state': joints}
                robot = sight.robot_pixels(view, simulated, scale=1., between=False)
                visibility = np.count_nonzero(mask & ~robot) / max(1, mask.sum())
                if visibility > initial_visibility:
                    options.append(((visibility-initial_visibility)/max(1,cost), arm, goal, hand))
        if not options:
            return None
        _, arm, goal, hand = max(options, key=lambda option: option[0])
        step = self.primitives.env.get_status()['step']
        self.view_attempts.add(('selected_mask', camera, step))
        if not self.run_move(arm, goal[:3,3], (hand.pitch, hand.yaw, hand.roll)):
            return None
        result = self.adapter._ground_for_perception('locate_candidate', query, camera, .2)
        bindings, candidates = result.result.get('binding_ids') or [], result.result.get('candidates') or []
        if not bindings or not candidates:
            return None
        masks = [self.adapter._current_candidate(bindings[0], c['number'])[2].astype(bool) for c in candidates]
        index, _, overlap = sam3_grasp.associate(mask, masks)
        if index is None:
            return None
        report = {'kind':'selected_region_view', 'arm':arm, 'before_native_step':step,
                  'after_native_step':self.primitives.env.get_status()['step'], 'mask_overlap':overlap}
        fresh = self.robo.locate_candidate(bindings[0], candidates[index]['number'])
        report['status'] = 'localized' if fresh.center_xyz is not None else 'unresolved'
        self.recovery.adaptation.append(report)
        self.recovery.phases.event('scene_adaptation', report=report)
        return fresh

    def set_next_operation(self, arm, *, contact_region=None):
        """Bind measured functional geometry for the next operation, not a task name.

        xyz_m is in the current world frame. A region is optional: ordinary
        transfers still use their native pose/path without feature inference.
        """
        if arm not in kin.ARMS:
            raise ValueError('Unknown arm')
        if contact_region is None:
            self.next_operations.pop(arm, None)
            return
        region = dict(contact_region)
        xyz = np.asarray(region.get('xyz_m'), dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError('contact_region requires measured xyz_m')
        if region.get('status') != 'ok':
            raise ValueError('An unresolved feature cannot justify changing a grasp')
        self.next_operations[arm] = {'region': region, 'hand': self.robo.state().arm(arm),
                                     'held': arm in self.perception.carried}

    def capture_local_surface(self, target, *, role="surface"):
        """Measure selected material; a failed auxiliary capture preserves native grasp."""
        from .surface_geometry import reconstruct
        belief = getattr(self, 'belief', None)
        if belief is None or not belief.enabled('geometry'):
            return
        samples = []
        sources = []
        step = self.primitives.env.get_status()['step']
        for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            observation, source = self.fresh_mask(target, camera)
            if observation is not None:
                view, mask, robot = observation
                rgb = tools._camera(tools._obs(self.primitives), camera)['color']
                samples.append((view, mask & ~robot, np.asarray(rgb).copy()))
                sources.append(source)
        if self.primitives.env.get_status()['step'] != step:
            return
        surface = reconstruct(samples, matcher=belief.matcher, min_world_z=kin.TABLE_Z-.003)
        surface.update(step=step, sources=sources, center=np.asarray(target.center).copy(),
                       grasp_surface=np.asarray(target.surface).copy())
        memory = belief.instances.setdefault(belief.active_instance, {})
        memory[role] = surface
        if surface['status'] == 'measured':
            from .support_motion import SupportMotion
            memory['support_tracker' if role == 'support' else 'object_tracker'] = SupportMotion(surface['points'], samples,
                                                       [source['camera'] for source in sources],
                                                       anchors_rc=surface.get('anchors_rc'))

    def select_contact(self, arm, located, *, pixel_rc=None, camera=None):
        """Bind a planner-selected material patch to an OpenVL instance.

        Pixels are optional: the native grasp remains the default. Explicit
        pixels must be on the current selected mask; their plane intersection
        is only a search seed, never a new depth measurement.
        """
        if arm not in kin.ARMS:
            raise ValueError('Unknown arm')
        identity = getattr(located, 'instance_id', None)
        matches = [t for t, _ in self.perception.targets if identity and t.instance_id == identity]
        if len(matches) != 1:
            raise ValueError('Select a retained OpenVL instance before selecting its contact')
        target = matches[0]
        self.contact_regions.pop(arm, None)
        if pixel_rc is None:
            return {'status': 'native_contact', 'instance_id': identity,
                    'grasp_xyz_m': list(target.center)}
        camera = camera or target.camera
        step = self.primitives.env.get_status()['step']
        if step != target.step:
            raise ValueError('Reobserve the instance before selecting pixels from a new frame')
        rc = np.asarray(pixel_rc, dtype=float)
        observation, source = self.fresh_mask(target, camera)
        if observation is None or rc.shape != (2,) or not np.isfinite(rc).all():
            raise ValueError('No current same-instance mask for the contact pixel')
        view, mask, robot = observation
        r, c = np.rint(rc).astype(int)
        if not (0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]) or not mask[r,c] or robot[r,c]:
            raise ValueError('Contact pixel is outside the visible selected instance')
        xy, valid = view.on_plane(np.array([rc[0]]), np.array([rc[1]]), target.top_z)
        if not valid[0]:
            raise ValueError('Contact ray does not intersect the observed surface prior')
        region = {'status': 'seed', 'kind': 'plane', 'xyz_m': [*xy[0], target.top_z],
                  'instance_id': identity, 'source': source, 'normal': [0.,0.,1.]}
        self.contact_regions[arm] = region
        return {'status': 'contact_seed', 'instance_id': identity, 'source': source,
                'grasp_xyz_m': [*xy[0], target.center[2]], 'depth_measured': False}

    def reserve_clearance(self, arm, reference, destination_xyz=None, *, direction_world=None,
                          pitch=None, yaw=None, roll=None):
        """Ground a planner-selected separation constraint using bound RGB geometry.

        destination_xyz is the intended final OBJECT center, not a transit TCP.
        The planner chooses the reference and relation; geometry locates the
        object boundary facing that reference. No task or object name dispatch.
        """
        if arm not in kin.ARMS:
            raise ValueError('Unknown arm')
        self.next_operations.pop(arm, None)
        start = self.perception.carried.get(arm)
        identity = getattr(reference, 'instance_id', None)
        refs = [t for t, _ in self.perception.targets if identity and t.instance_id == identity]
        if start is None or len(refs) != 1 or identity == start.target.instance_id:
            raise ValueError('Need a confirmed held instance and a distinct localized reference')
        ref = refs[0]
        if ref.step != self.primitives.env.get_status()['step']:
            raise ValueError('Reobserve the reference before binding a continuation constraint')
        if (destination_xyz is None) == (direction_world is None):
            raise ValueError('Supply either an intended object center or a planned separation direction')
        destination = None
        if destination_xyz is not None:
            destination = np.asarray(destination_xyz, dtype=float)
            if destination.shape != (3,) or not np.isfinite(destination).all():
                raise ValueError('Need a finite intended object center')
        direction = (np.asarray(ref.center) - destination if destination is not None
                     else np.array(direction_world,dtype=float))
        if direction.shape != (3,) or not np.isfinite(direction).all():
            raise ValueError('Need a finite planned separation direction')
        if np.linalg.norm(direction) < 1e-6:
            raise ValueError('Coincident centers cannot define a separation direction')
        direction /= np.linalg.norm(direction)
        hand = self.robo.state().arm(arm)
        angles = [hand.pitch if pitch is None else pitch, hand.yaw if yaw is None else yaw,
                  hand.roll if roll is None else roll]
        final_rotation = kin.orientation(*angles)
        initial_rotation = kin.rot_from_quat(start.hand.eef_quat)
        initial_direction = initial_rotation @ final_rotation.T @ direction
        target = start.target
        if target.instance_id is None or target.views < 2 or target.note:
            return {'status': 'unresolved', 'reason': 'held_surface_geometry_unconfirmed'}
        # The retained top silhouette only supports lateral extent, not hidden
        # vertical faces or cavities. Abstain rather than reuse table height.
        if abs(initial_direction[2]) > .15:
            return {'status': 'unresolved', 'reason': 'surface_does_not_support_direction'}
        initial_direction[2] = 0.
        initial_direction /= np.linalg.norm(initial_direction)
        extent = float(np.quantile((target.surface-np.asarray(target.center)) @ initial_direction, .95))
        if extent <= 0:
            return {'status': 'unresolved', 'reason': 'missing_surface_extent'}
        initial_face = np.asarray(target.center) + extent * initial_direction
        transform = pose(hand.tcp_pos, kin.rot_from_quat(hand.eef_quat)) @ np.linalg.inv(
            pose(start.hand.tcp_pos, initial_rotation))
        region = {'status': 'ok', 'kind': 'clearance_corridor',
                  'xyz_m': (transform @ np.r_[initial_face,1.])[:3].tolist(),
                  'axis': (transform[:3,:3] @ initial_direction).tolist(),
                  'radius_m': .002, 'sigma_m': .002,
                  'instance_id': target.instance_id, 'reference_instance_id': identity,
                  'source_step': ref.step, 'source': 'bound_rgb_surface_and_planned_relation'}
        self.set_next_operation(arm, contact_region=region)
        report = {'status': 'bound', 'region': region,
                  'destination_object_xyz_m': None if destination is None else destination.tolist(),
                  'reference_measurement': {'instance_id':identity,'source_step':ref.step,
                      'center_xyz_m':list(ref.center),
                      **{key:getattr(reference,key,None) for key in
                         ('width_m','length_m','long_axis_deg','top_z','views','note')}}}
        self.recovery.phases.event('operation_constraint', report=report)
        return report

    def infer_continuation(self, arm, target, goal):
        """One semantic query per confirmed grasp, at the execution boundary.

        This supplies the existing continuation checker; it cannot command a
        move or convert an unresolved relation into a grasp failure.
        """
        key=(arm,target.instance_id,target.step)
        if key in self.operation_requests or len(self.operation_requests)>=2:
            return
        self.operation_requests.add(key)
        from PIL import Image
        from .instruction_grounding import continuation
        from time import monotonic
        began=monotonic()
        report={'kind':'operation_grounding','instance_id':target.instance_id,
                'source_step':self.primitives.env.get_status()['step']}
        try:
            obs=tools._obs(self.primitives)
            image=Image.fromarray(obs['vision']['cam_head']['color'][...,:3])
            root=getattr(self.recovery.phases,'root',None)
            if root is not None:
                name=f'operation_{len(self.operation_requests):02d}_head.png'
                image.save(root/name)
                report['source_image']=name
            decision=continuation(image,
                                  self.recovery.kit.general_harness.task,target.query)
            report['decision']=decision
            report['status']=decision['relation']
            if decision['relation']=='separation':
                reference=self.robo.locate(decision['reference'],camera='cam_head')
                start=self.perception.carried[arm]
                initial=pose(start.hand.tcp_pos,kin.rot_from_quat(start.hand.eef_quat))
                planned_center=(goal @ np.linalg.solve(initial,np.r_[target.center,1.]))[:3]
                normal=goal[:3,:3] @ initial[:3,:3].T @ np.array([0.,0.,1.])
                direction=np.asarray(reference.center_xyz)-planned_center
                direction-=normal*np.dot(direction,normal)
                pitch,yaw,roll=kin.angles(goal[:3,:3])
                grounded=self.reserve_clearance(arm,reference,direction_world=direction,
                                                 pitch=pitch,yaw=yaw,roll=roll)
                report['planned_object_center_xyz_m']=planned_center.tolist()
                report.update(status=grounded['status'],grounding=grounded)
        except Exception as exc:
            report.update(status='unresolved',reason=type(exc).__name__)
        report['elapsed_s']=monotonic()-began
        self.recovery.adaptation.append(report)
        self.recovery.phases.event('scene_adaptation',report=report)

    def fresh_mask(self, target, camera):
        memory = getattr(self.primitives, 'instance_geometry', None)
        if memory is not None:
            target = memory.predict_target(target)
        result = self.adapter._ground_for_perception("locate_candidate", target.query, camera, .2)
        result.result["route_status"] = "active_observation"
        bindings = result.result.get("binding_ids") or []
        candidates = result.result.get("candidates") or []
        if not bindings or not candidates:
            return None, None
        binding = bindings[0]
        obs = tools._obs(self.primitives)
        view = tools._view(camera, tools._shown(obs))
        if view is None:
            return None, None
        robot = sight.robot_pixels(view, tools._shown(obs), own=tools._WRISTS.get(camera),
                                   scale=1., between=False)
        masks = [self.adapter._current_candidate(binding, candidate["number"])[2].astype(bool)
                 for candidate in candidates]
        index, _, overlap = sam3_grasp.associate(sam3_grasp.expected_region(view, target.surface, robot),
                                                sam3_grasp.clean_masks(masks, robot))
        if index is None or overlap < .40:
            return None, None
        number = candidates[index]["number"]
        source = {"binding_id": binding, "candidate_number": number, "camera": camera,
                  "frame": result.result["source"]["image_id"], "mask_overlap": overlap,
                  "native_step": self.primitives.env.get_status()["step"]}
        return (view, masks[index], robot), source

    def feature_alignment_goal(self, arm, held_xyz, destination_xyz, *, direction,
                               clearance, held_axis=None):
        """Return a bounded TCP goal for independently measured contact geometry."""
        return feature_goal(self.robo.state().arm(arm), held_xyz, destination_xyz, direction=direction,
                            clearance=clearance, held_axis=held_axis)

    def plan_feature_mating(self, arm, opening, reference, clearances):
        """Check approach and return paths for an opening and a measured reference axis."""
        if arm not in kin.ARMS or len(clearances) < 2:
            raise ValueError("Provide a valid arm and at least two standoffs")
        if opening.get("status") != "ok" or reference.get("status") != "ok":
            return None
        state = self.robo.state()
        hand = state.arm(arm)
        options = candidate_mating_poses(hand, opening["center_xyz_m"], opening["axis"],
                                        reference["tip_xyz_m"], reference["axis"], clearances)
        return next((poses for poses in options if self.plan(
            arm, hand.joints, (*poses, poses[0]), state) is not None), None)

    def fresh_binding(self, target, camera):
        observation, source = self.fresh_mask(target, camera)
        if observation is None:
            return None, None
        memory = getattr(self.primitives, 'instance_geometry', None)
        previous = memory.selected if memory is not None else None
        try:
            if memory is not None:
                memory.selected = target.instance_id
            return self.robo.locate_candidate(source["binding_id"], source["candidate_number"]), source
        finally:
            if memory is not None:
                memory.selected = previous

    def measure_contact(self, target, seed, *, samples=None, normal=None):
        """Measure a selected material patch; temporal views are scoped to one stationary precontact scan."""
        if normal is None:
            # The bound contact surface defines the tangent prior. The instance
            # prediction below can include side walls; its PCA is not a contact normal.
            _, _, basis = np.linalg.svd(target.surface - np.mean(target.surface, axis=0), full_matrices=False)
            normal = basis[-1]
        memory = getattr(self.primitives, 'instance_geometry', None)
        if memory is not None:
            target = memory.predict_target(target)
        obs = tools._obs(self.primitives)
        samples = [] if samples is None else samples
        cameras = []
        for camera in sorted(obs.get('vision', {}), key=lambda name: name != target.camera):
            view, masks, robot = sam3_grasp.observe(self.primitives, obs, camera, target.query)
            if view is None:
                continue
            index, _, overlap = sam3_grasp.associate(
                sam3_grasp.expected_region(view, target.surface, robot),
                sam3_grasp.clean_masks(masks, robot))
            if index is None or overlap < .40:
                continue
            if not any(np.allclose(view.pose, prior[0].pose, atol=1e-5) for prior in samples):
                samples.append((view, masks[index] & ~robot, obs['vision'][camera]['color']))
            cameras.append(camera)
        result = measure_contact_patch(samples, seed, normal=normal)
        result.update(cameras=cameras, step=self.primitives.env.get_status()['step'],
                      instance_id=target.instance_id)
        if result['status'] == 'measured' and memory is not None and target.instance_id in memory.records:
            memory.observe_contact(target.instance_id, result)
        return result

    def record_release(self, arm, start, hand):
        self.next_operations.pop(arm, None)
        self.contact_regions.pop(arm, None)
        target = start.target
        # Native motion already propagated the held instance and marked release.
        # Retain that search prediction; it is not a measured support height.
        rotation = kin.rot_from_quat(hand.eef_quat) @ kin.rot_from_quat(start.hand.eef_quat).T

        def at_release(points):
            return (np.asarray(points) - start.hand.tcp_pos) @ rotation.T + hand.tcp_pos

        seed = replace(target, center=tuple(at_release(target.center)), surface=at_release(target.surface))
        self.released[arm] = (seed, hand, self.primitives.env.get_status()["step"])

    def contact_goal(self, params, nominal, measurement):
        """Choose a native-reachable contact inside the measured uncertainty.

        No movement or new path policy: the original executor still executes the
        selected goal. Never require a submillimetre estimate to penetrate the
        robot's own collision boundary when an equivalent contact is feasible.
        """
        state = self.robo.state()
        arm = params['arm']
        hand = state.arm(arm)
        sigma = np.asarray(measurement['std_xyz_m'])
        offsets = [np.zeros(3), *sorted([sign*np.eye(3)[i]*sigma[i] for i in range(3)
                                       for sign in (-1, 1)], key=np.linalg.norm)]
        for offset in offsets:
            goal, angles = tools._target(arm, hand.joints, nominal+offset,
                                         params['pitch'], params['yaw'], params['roll'])
            goals = [goal]
            if hand.gripper >= tools.OPEN_FOR_HALF_TURN and params['gripper'] != self.robo.CLOSE:
                goals.append(tools._target(arm, hand.joints, nominal+offset,
                                           angles[0], angles[1], angles[2]+180)[0])
            if any(self.plan(arm, hand.joints, (goal,), state, path=params['path']) is not None for goal in goals):
                measurement['command_offset_m'] = offset.tolist()
                return nominal+offset
        return nominal

    def measure_placed_target(self, arm, *, consume_view=None):
        """After withdrawing an open gripper, observe its last verified released instance."""
        before = self.primitives.env.get_status()["step"]
        report = {"kind": "placed_target_height", "arm": arm, "before_native_step": before, "sources": []}
        restored = True
        observations = []
        visited = []

        def finish(status, geometry=None):
            report.update(status=status, restored=restored,
                          after_native_step=self.primitives.env.get_status()["step"])
            if geometry:
                report.update(geometry)
            self.recovery.adaptation.append(report)
            self.recovery.phases.event("scene_adaptation", report=report)
            return report

        if arm not in self.released:
            return finish("no_verified_release")
        target, release_hand, release_step = self.released[arm]
        # Scope evidence and physical-view budget to a release, not a tool call.
        # Direct public calls and coordinator calls must share the same history.
        if not hasattr(self, 'placed_sessions'):
            self.placed_sessions = {}
        key = (arm, release_step)
        session = self.placed_sessions.setdefault(key, {'observations': [], 'visited': [],
                                                       'sources': [], 'attempts': 0, 'textures': []})
        observations, visited = session['observations'], session['visited']
        report['sources'] = list(session['sources'])
        if session['attempts'] >= 3:
            return finish('view_budget_exhausted')
        report.update(target=target.query, target_source_step=target.step, release_native_step=release_step)
        hand = self.robo.state().arm(arm)
        if hand.gripper < .90 or np.linalg.norm(np.subtract(hand.tcp_pos, release_hand.tcp_pos)) < .06:
            return finish("withdraw_open_gripper_first")
        radius = float(np.clip(max(np.ptp(target.surface, axis=0)) + .025, .045, .12))

        def observe(camera, baseline=None):
            observation, source = self.fresh_mask(target, camera)
            if observation is not None:
                if baseline is not None:
                    source["wrist_displacement_m"] = baseline
                observations.append(observation)
                image = tools._camera(tools._obs(self.primitives), camera)['color']
                session.setdefault('textures', []).append((observation[0], observation[1] & ~observation[2],
                                                           np.asarray(image).copy()))
                report["sources"].append(source)
                session["sources"].append(source)

        if not any(source["camera"] == "cam_head" for source in session["sources"]):
            observe("cam_head")
        geometry = None
        for observer in (arm, other(arm), arm):
            if self.spare() < 30:
                break
            state = self.robo.state()
            fixed_arm = other(observer)
            initial, stationary = state.arm(observer), state.arm(fixed_arm)
            if initial.gripper < .90:
                continue
            fixed = {f"{fixed_arm}_arm_joint_state": stationary.joints,
                     f"{fixed_arm}_ee_joint_state": stationary.gripper}
            start_view = sight.wrist_view([*initial.eef_pos, *initial.eef_quat])

            def visibility(view):
                if np.linalg.norm(view.pos - start_view.pos) < .025:
                    return None
                if any(np.linalg.norm(view.pos - previous) < .025 for previous in visited):
                    return None
                robot = sight.robot_pixels(view, fixed, between=False)
                region = sam3_grasp.expected_region(view, target.surface, robot)
                if region is None:
                    return None
                rows, cols = np.nonzero(region)
                edge = min(rows.min(), cols.min(), view.shape[0]-1-rows.max(),
                           view.shape[1]-1-cols.max())
                if edge < 10:
                    return None
                # Stereo needs a shared surface, not maximal appearance change.
                wrist_views = [v for (v, _, _), source in zip(observations, session['sources'])
                               if source['camera'] != 'cam_head']
                rotation_cost = 1.
                if wrist_views:
                    old_ray = wrist_views[-1].pos - target.center
                    new_ray = view.pos - target.center
                    angle = np.degrees(np.arccos(np.clip(np.dot(old_ray,new_ray) /
                                       (np.linalg.norm(old_ray)*np.linalg.norm(new_ray)), -1, 1)))
                    if not 5. <= angle <= 25.:
                        return None
                    rotation_cost = 1. + angle/25.
                ray = view.pos - target.center
                ray /= np.linalg.norm(ray)
                diversity = []
                for existing, _, _ in observations:
                    previous = existing.pos - target.center
                    previous /= np.linalg.norm(previous)
                    diversity.append(np.linalg.norm(ray[:2] - previous[:2]))
                separation = min(diversity, default=1.)
                if separation < .10:
                    return None
                return np.sqrt(region.sum()) * min(separation, .3) * min(edge/50., 1.) / rotation_cost

            option = select_wrist_pose(observer, initial, fixed_arm, stationary, target.center,
                                       score_view=visibility, step_budget=min(42, self.spare() - 2),
                                       near_views=True)
            if option is None:
                continue
            if session["attempts"] >= 3:
                break
            if consume_view is not None and not consume_view():
                break
            session["attempts"] += 1
            try:
                if self.run_move(observer, option[0], (option[1], option[2], 0.)):
                    wrist = self.robo.state().arm(observer)
                    moved_view = sight.wrist_view([*wrist.eef_pos, *wrist.eef_quat])
                    visited.append(moved_view.pos)
                    baseline = float(np.linalg.norm(moved_view.pos - start_view.pos))
                    if baseline >= .025:
                        observe(f"cam_{observer}_wrist", baseline)
            finally:
                restored = self.run_move(observer, initial.tcp_pos, (initial.pitch, initial.yaw, initial.roll))
            if not restored or np.linalg.norm(np.subtract(
                    self.robo.state().arm(fixed_arm).tcp_pos, stationary.tcp_pos)) > .002:
                restored = False
                return finish("restore_failed")
            diagnostics = {}
            geometry = measure_silhouettes(observations, target.center, radius, diagnostics=diagnostics)
            report["geometry_diagnostics"] = diagnostics
            patch = measure_textured_plane(session.get('textures', []))
            if patch['status'] != 'measured':
                patch = measure_plane_sweep(session.get('textures', []), float(np.median(target.surface[:, 2])))
            report['texture_geometry'] = patch
            belief = getattr(self, 'belief', None)
            if belief is not None and belief.enabled('geometry'):
                from .surface_geometry import reconstruct, register
                reference = belief.instances.get(getattr(belief, 'active_instance', None), {}).get('surface')
                current_surface = reconstruct(session.get('textures', []), matcher=belief.matcher, min_world_z=kin.TABLE_Z-.003)
                motion = register(reference or {}, current_surface)
                report['local_surface_motion'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                  for k,v in motion.items()}
                if motion['status'] == 'measured':
                    rotation, translation = motion['rotation'], motion['translation']
                    center = rotation @ reference['center'] + translation
                    transformed_surface = reference['grasp_surface'] @ rotation.T + translation
                    # Reuse a grasp only through the measured rigid object transform.
                    # The stored release grasp is already in the released frame.
                    # It cannot be transformed again from the initial object pose.
                    # Return new measured geometry; let native planning select a grasp.
                    geometry = {'center_xyz_m': center.tolist(),
                                'surface_z_m': float(np.max(transformed_surface[:,2])),
                                'surface_points_m': transformed_surface.tolist(),
                                'method': 'matched_local_surface_se3',
                                'position_semantics': 'initial grasp center prior propagated by measured surface motion',
                                'conditions': reference['conditions'],
                                'rotation_changed': motion['angle_deg'] >= 2.,
                                'sigma_m': motion['sigma_m']}
                    break
                if reference is not None and reference.get('status') == 'measured':
                    geometry = None
                    report['reason'] = 'rigid_motion_unresolved_no_height_only_reuse'
                    break
                # Without a measured template the legacy estimate remains conditional.

            # The bound surface is an existing horizontal top-plane template. Only
            # update its height; do not use the visual hull's inflated bounds as center.
            if patch['status'] == 'measured' and np.ptp(target.surface[:, 2]) < .002:
                shift_z = patch['surface_z_m'] - float(np.median(target.surface[:, 2]))
                center = np.asarray(target.center) + [0., 0., shift_z]
                geometry = {'center_xyz_m': center.tolist(), 'surface_z_m': patch['surface_z_m'],
                            'method': 'matched_texture_plane_translation'}
                break
            geometry = None
        if not any(source["camera"] != "cam_head" for source in report["sources"]):
            return finish("no_verified_wrist_view")
        if geometry is not None:
            center = geometry["center_xyz_m"]
            # Move the verified contact with the observed translation of the released instance.
            shift = np.subtract(center, target.center)
            surface = np.asarray(geometry.get('surface_points_m', target.surface + shift))
            step = self.primitives.env.get_status()["step"]
            rebound = replace(target, step=step, center=tuple(center), surface=surface,
                              top_z=float(np.max(surface[:, 2])), views=len(observations), note=None)
            for index in range(len(self.perception.targets) - 1, -1, -1):
                previous, _ = self.perception.targets[index]
                if previous.query == target.query and np.linalg.norm(np.subtract(previous.center, center)) < .025:
                    del self.perception.targets[index]
            self.perception.targets.append((rebound, tools._obs(self.primitives)))
            if not geometry.get('rotation_changed'):
                geometry["regrasp_xyz_m"] = (release_hand.tcp_pos + shift).tolist()
                geometry["regrasp_angles_deg"] = [release_hand.pitch, release_hand.yaw, release_hand.roll]
        return finish("measured" if geometry else "height_unconfirmed", geometry)

    def prepare_contact(self, params, *, consume_view=None, contact_region=None):
        arm, xyz = params["arm"], np.asarray(params["xyz"], dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            return None
        state = self.robo.state()
        hand = state.arm(arm)
        if not close_approach(np.asarray(hand.tcp_pos), xyz) or params.get("operation") in ("press", "transit"):
            return None
        if hand.gripper < .90:
            return None
        targets = sorted(((np.linalg.norm(np.subtract(t.center, xyz)), i, t)
                          for i, (t, _) in enumerate(self.perception.targets)), key=lambda item: item[:2])
        if not targets or targets[0][0] > .055:
            if params.get("operation") == "grasp":
                return {"kind": "precontact_view", "status": "missing_instance_anchor",
                        "before_xyz_m": xyz.tolist()}
            return None
        target = targets[0][2]
        if contact_region is not None and contact_region.get('instance_id') != target.instance_id:
            return {'kind': 'precontact_view', 'status': 'contact_instance_changed'}
        ambiguous = len(targets) > 1 and targets[1][0] - targets[0][0] < .018
        if target.views >= 2 and not target.note and not ambiguous and contact_region is None:
            return None
        report = {"kind": "precontact_view", "target": target.query, "before_xyz_m": xyz.tolist(),
                  "before_native_step": self.primitives.env.get_status()["step"]}
        if ambiguous:
            return {**report, "status": "competing_instance_anchors"}
        key = (target.query, *np.rint(np.asarray(target.center) / .04))
        if key in self.view_attempts or len(self.view_attempts) >= 4 or self.spare() < 48:
            return {**report, "status": "view_budget_unavailable"}
        self.view_attempts.add(key)
        intended_offset = xyz - np.asarray(target.center)
        # Reacquire the same instance in the fixed camera before refining its
        # contact. A rough initial height cannot define the gripper's insertion
        # depth or the search volume of a millimetre-scale surface measurement.
        if target.note and contact_region is None:
            fresh, _ = self.fresh_binding(target, 'cam_head')
            if fresh is not None and fresh.center_xyz is not None and fresh.views >= 2 and not fresh.note:
                matches = [t for t, _ in self.perception.targets if t.instance_id == target.instance_id]
                if matches:
                    target = matches[-1]
                    xyz = np.asarray(fresh.center_xyz) + intended_offset
        seed = (np.asarray(contact_region['xyz_m'], dtype=float) if contact_region is not None
                else np.r_[xyz[:2], target.top_z])
        # A material patch is not an aperture. Do not silently apply a plane model
        # to an opening/axis whose missing geometry requires another observation model.
        if contact_region is not None and contact_region.get('kind', 'plane') != 'plane':
            return {**report, 'status': 'contact_feature_requires_correspondence'}
        samples = []
        normal = (contact_region or {}).get('normal')
        contact = self.measure_contact(target, seed, samples=samples, normal=normal)
        if contact['status'] == 'measured':
            corrected = self.contact_goal(params, xyz + np.subtract(contact['xyz_m'], seed), contact)
            return {**report, 'status': 'contact_updated', 'contact_measurement': contact,
                    'after_xyz_m': corrected.tolist(),
                    'after_native_step': self.primitives.env.get_status()['step']}
        for observer in (other(arm), arm):
            initial, stationary = state.arm(observer), state.arm(other(observer))
            if initial.gripper < .90 or (observer == arm and initial.tcp_pos[2] < target.top_z + .065):
                continue
            fixed_arm = other(observer)
            fixed = {f"{fixed_arm}_arm_joint_state": stationary.joints,
                     f"{fixed_arm}_ee_joint_state": stationary.gripper}

            def visibility(view):
                robot = sight.robot_pixels(view, fixed, between=False)
                expected = sam3_grasp.expected_region(view, target.surface, robot)
                if expected is None:
                    return None
                # Pixel sensitivity to the next contact, rather than whole-object area.
                samples = seed + np.vstack([np.zeros(3), np.eye(3) * .005])
                r, c, depth = view.project(samples)
                if np.any(depth <= .02):
                    return None
                ri, ci = int(round(r[0])), int(round(c[0]))
                if not (0 <= ri < robot.shape[0] and 0 <= ci < robot.shape[1]) or robot[ri, ci]:
                    return None
                ray = seed - view.pos
                reference = seed - sight.head_view().pos
                parallax = np.linalg.norm(np.cross(ray, reference)) / (np.linalg.norm(ray) * np.linalg.norm(reference))
                return float(np.linalg.norm(np.c_[r[1:]-r[0], c[1:]-c[0]])) * (.1 + parallax)

            option = select_wrist_pose(observer, initial, fixed_arm, stationary, seed, score_view=visibility,
                                       step_budget=min(44, self.spare() - 10))
            if option is None:
                continue
            observed, source = None, None
            if consume_view is not None and not consume_view():
                break
            try:
                if self.run_move(observer, option[0], (option[1], option[2], 0.)):
                    observed = self.measure_contact(target, seed, samples=samples, normal=normal)
                    source = {'cameras': observed['cameras'], 'native_step': observed['step']}
            finally:
                restored = self.run_move(observer, initial.tcp_pos, (initial.pitch, initial.yaw, initial.roll))
            report.update(source=source, restored=restored,
                          after_native_step=self.primitives.env.get_status()["step"])
            if (not restored or np.linalg.norm(np.subtract(
                    self.robo.state().arm(fixed_arm).tcp_pos, stationary.tcp_pos)) > .002):
                return {**report, "status": "restore_failed"}
            if observed is None or observed['status'] != 'measured':
                return {**report, "status": "contact_geometry_unconfirmed", 'contact_measurement': observed}
            correction = np.subtract(observed['xyz_m'], seed)
            if np.linalg.norm(correction) > .035:
                return {**report, "status": "geometry_changed_outside_contact_tolerance"}
            corrected = self.contact_goal(params, xyz + correction, observed)
            if params["gripper"] == self.robo.CLOSE:
                return {**report, "status": "separate_approach_from_close", "after_xyz_m": corrected.tolist()}
            return {**report, "status": "contact_updated", "after_xyz_m": corrected.tolist(),
                    'contact_measurement': observed}
        return {**report, "status": "no_clear_view_round_trip"}

    def spare(self):
        status = self.primitives.env.get_status()
        return status.get("step_limit", 0) - status["step"]

    def run_move(self, arm, xyz, angles, grip=0):
        result = self.recovery.exact_move(arm, xyz, *angles, gripper=grip)
        return result.reached and not (result.blocked or result.ik_error or result.truncated)

    def plan(self, arm, q, legs, state, *, path="line"):
        home = self.robo.state(0).arm(arm).joints
        fixed = self.anchors(other(arm), state.arm(other(arm)).joints)
        cost = 0
        for leg in legs:
            ways, _, error, note = tools._plan(arm, q, leg, path, {arm: home})
            if not ways or error or note:
                return None
            if any(np.min(np.linalg.norm(self.anchors(arm, way)[:, None] - fixed, axis=2)) < .09
                   for way in ways):
                return None
            q = ways[-1]
            cost += len(ways) + tools.SETTLE_ACTIONS
        return q, cost

    @staticmethod
    def anchors(arm, q):
        return np.array([t[:3, 3] for t in kin.frames(arm, q)[2:]] + [kin.tcp(kin.fk(arm, q))])

    def clear_pad(self, xy, radius):
        offsets = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1],
                            [.7, .7], [.7, -.7], [-.7, .7], [-.7, -.7]])
        points = np.column_stack((xy + radius * offsets, np.full(len(offsets), kin.TABLE_Z)))
        if any((points[:, axis].min() < limits[0] + .04 or points[:, axis].max() > limits[1] - .04)
               for axis, limits in enumerate((kin.TABLE_X, kin.TABLE_Y))):
            return False
        obs = tools._obs(self.primitives)
        view = tools._view("cam_head", tools._shown(obs))
        rows, cols, depths = view.project(points)
        robot = sight.robot_pixels(view, tools._shown(obs), between=False)
        for r, c, depth in zip(np.rint(rows).astype(int), np.rint(cols).astype(int), depths, strict=True):
            if (depth <= 0 or not (0 <= r < view.shape[0] and 0 <= c < view.shape[1]) or robot[r, c]
                    or tools.probe(self.primitives, r, c, "cam_head").get("surface") != "table"):
                return False
        return True

    def continue_transport(self, params, *, reason=None, accept_grasp=None, regrasp_candidates=None):
        arm = params["arm"]
        start = self.perception.carried.get(arm)
        if (start is None or params["gripper"] == self.robo.OPEN or self.spare() < 115
                or params.get("operation") == "press" or params["xyz"][2] < kin.TABLE_Z + .07):
            return None
        state = self.robo.state()
        hand = state.arm(arm)
        target = start.target
        if (state.truncated or hand.gripper <= tools.HOLD_MIN_OPENING or target.width is None
                or target.width > .095 or start.hand.pitch < 75 or hand.tcp_pos[2] < target.top_z + .04):
            return None
        goal, _ = tools._target(arm, hand.joints, params["xyz"], params["pitch"], params["yaw"], params["roll"])
        stored = self.next_operations.get(arm)
        if stored and stored['region'].get('instance_id') not in (None, target.instance_id):
            self.next_operations.pop(arm, None)
        if (self.recovery.operation_assistance and arm not in self.next_operations
                and hasattr(self, 'operation_requests')):
            self.infer_continuation(arm,target,goal)
            state = self.robo.state()
            hand = state.arm(arm)
        operation = getattr(self, 'next_operations', {}).get(arm)
        if operation is not None and accept_grasp is None:
            from .interaction_loop import functional_region_clear
            reference = operation['hand']
            reference_pose = pose(reference.tcp_pos, kin.rot_from_quat(reference.eef_quat))
            initial_pose = pose(start.hand.tcp_pos, kin.rot_from_quat(start.hand.eef_quat))
            region = operation['region']
            # Feature coordinates follow the grasped object; rotating the wrist
            # must not leave the protected region at its old world position.
            if not operation['held']:
                reference_pose = initial_pose
            local = np.linalg.solve(reference_pose, np.r_[region['xyz_m'], 1.])
            initial_region = {**region, 'xyz_m': (initial_pose @ local)[:3]}
            if region.get('axis') is not None:
                initial_region['axis'] = initial_pose[:3,:3] @ reference_pose[:3,:3].T @ region['axis']
            if not functional_region_clear(initial_pose, target.width, initial_region):
                reason = 'functional_region_occupied'
                def accept_grasp(candidate, release):
                    transform = release @ np.linalg.inv(initial_pose)
                    feature = {**initial_region,
                               'xyz_m': (transform @ np.r_[initial_region['xyz_m'], 1.])[:3]}
                    if initial_region.get('axis') is not None:
                        feature['axis'] = transform[:3,:3] @ initial_region['axis']
                    return functional_region_clear(candidate, target.width, feature)
        if reason is None and self.plan(arm, hand.joints, (goal,), state, path=params["path"]) is not None:
            return None
        if (reason is None and params['path'] != 'auto'
                and self.plan(arm, hand.joints, (goal,), state, path='auto') is not None):
            # A different native path is sufficient. Keep the original result
            # and its path advice; do not turn a line failure into a regrasp.
            return None
        # Preserve the orientation in which the instance was localized until it is deposited.
        rotation = kin.rot_from_quat(start.hand.eef_quat)
        current_rotation = kin.rot_from_quat(hand.eef_quat)
        key = (arm, target.query, *np.rint(goal[:3, 3] / .04))
        if key in self.stage_attempts or len(self.stage_attempts) >= 2:
            return None
        self.stage_attempts.add(key)
        report = {"kind": "restage_regrasp", "target": target.query, "arm": arm,
                  "trigger": reason or "continuation_unreachable",
                  "requested_tcp_xyz_m": goal[:3, 3].tolist(), "direct_path_feasible": False,
                  "before_native_step": self.primitives.env.get_status()["step"]}
        # Pad centres are offset in workspace directions, independent of object labels or task.
        side = -1 if arm == "left" else 1
        radius = max(.045, np.linalg.norm(np.ptp(target.surface[:, :2], axis=0)) / 2 + .015)
        if radius > .095:
            return None
        raised_xyz = np.array(hand.tcp_pos)
        raised_xyz[2] = max(raised_xyz[2], start.hand.tcp_pos[2] + .12)
        raised = pose(raised_xyz, rotation)
        clearance = (pose(raised_xyz, current_rotation),) if kin.rotation_error(rotation, current_rotation) > 5 else ()
        for xy in ([side * .13, -.07], [-side * .13, -.07], [0., -.15], [side * .10, .10]):
            shift = np.array([*xy, 0.])
            shifted = np.asarray(target.center) + shift
            if not self.clear_pad(shifted[:2], radius):
                continue
            release = pose(np.asarray(start.hand.tcp_pos) + shift + [0., 0., .003], rotation)
            above = pose([*release[:2, 3], raised_xyz[2]], rotation)
            staging = (*clearance, raised, above, release, above)
            staged = self.plan(arm, hand.joints, staging, state)
            if staged is None:
                continue
            if regrasp_candidates is not None:
                candidates = regrasp_candidates(release)
            else:
                # Reuse native-surface grasp proposals: alternate contact locations
                # as well as wrist headings, screened before releasing the object.
                from .interaction_loop import grasp_options
                staged_target = replace(target, center=tuple(shifted), surface=target.surface + shift)
                candidates = []
                for candidate, _ in grasp_options(staged_target, start.hand):
                    candidate[2, 3] = release[2, 3]
                    candidates.append(candidate)
            for reclose in candidates:
                orientation = reclose[:3, :3]
                if np.ptp(target.surface @ orientation[:, 1]) > .105:
                    continue
                if accept_grasp is not None and not accept_grasp(reclose, release):
                    continue
                hover = pose([*reclose[:2, 3], above[2, 3]], orientation)
                equivalent = regrasp_goal(goal, release, reclose)
                legs = (hover, reclose, hover, equivalent)
                continuation = self.plan(arm, staged[0], legs, state)
                if continuation and staged[1] + continuation[1] + 30 <= self.spare():
                    report["pad_xyz_m"] = shifted.tolist()
                    report["alternate_goal_tcp_xyz_m"] = equivalent[:3, 3].tolist()
                    report["regrasp_angles_deg"] = list(kin.angles(orientation))
                    report["alternate_goal_angles_deg"] = list(kin.angles(equivalent[:3, :3]))
                    result = self.execute_stage(report, target, staging, legs, shift)
                    if result.get('status') == 'continuation_reached':
                        getattr(self, 'next_operations', {}).pop(arm, None)
                    result["after_native_step"] = self.primitives.env.get_status()["step"]
                    return result
        return {**report, "status": "no_clear_pad_and_reachable_continuation"}

    def move_pose(self, arm, matrix, grip=0):
        return self.run_move(arm, matrix[:3, 3], kin.angles(matrix[:3, :3]), grip)

    def execute_stage(self, report, target, staging, legs, shift):
        arm = report["arm"]
        for leg in staging[:-1]:
            if not self.move_pose(arm, leg, self.robo.CLOSE):
                return {**report, "status": "staging_motion_failed"}
            if self.robo.state().arm(arm).gripper <= tools.HOLD_MIN_OPENING:
                self.perception.carried.pop(arm, None)
                return {**report, "status": "staging_grasp_lost"}
        opened = self.grip(arm, self.robo.OPEN)
        self.perception.after("set_gripper", arm, self.robo.OPEN, opened, None)
        if opened.truncated or opened.opening < .90 or not self.move_pose(arm, staging[-1], self.robo.OPEN):
            return {**report, "status": "staging_release_incomplete"}
        relocated = replace(target, center=tuple(np.asarray(target.center) + shift), surface=target.surface + shift)
        observed, source = self.fresh_binding(relocated, "cam_head")
        if observed is None or observed.center_xyz is None or source is None:
            return {**report, "status": "staged_instance_unconfirmed"}
        delta = np.subtract(observed.center_xyz, relocated.center)
        if np.linalg.norm(delta) > .020:
            return {**report, "status": "staged_instance_outside_regrasp_tolerance", "source": source}
        corrected = [leg.copy() for leg in legs]
        for leg in corrected[:3]:
            leg[:3, 3] += delta
        state = self.robo.state()
        if self.plan(arm, state.arm(arm).joints, corrected, state) is None:
            return {**report, "status": "fresh_regrasp_path_unreachable", "source": source}
        if not all(self.move_pose(arm, leg, self.robo.OPEN) for leg in corrected[:2]):
            return {**report, "status": "regrasp_approach_failed", "source": source}
        check = self.perception.before("set_gripper", arm, self.robo.CLOSE)
        if check is None or check.target is None or check.target.query != target.query:
            return {**report, "status": "regrasp_binding_lost", "source": source}
        closed = self.grip(arm, self.robo.CLOSE)
        self.perception.after("set_gripper", arm, self.robo.CLOSE, closed, check)
        if not closed.holding:
            return {**report, "status": "regrasp_empty", "source": source}
        lift = self.recovery.exact_move(arm, corrected[2][:3, 3], *kin.angles(corrected[2][:3, :3]),
                                       gripper=self.robo.CLOSE)
        reading = self.perception.after("move_to", arm, self.robo.CLOSE, lift, None)
        if not lift.reached or not reading or reading["status"] != "confirmed":
            return {**report, "status": "regrasp_lift_unconfirmed", "source": source}
        reached = self.move_pose(arm, corrected[-1], self.robo.CLOSE)
        return {**report, "status": "continuation_reached" if reached else "continuation_incomplete",
                "source": source}
