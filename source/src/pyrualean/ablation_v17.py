"""Matched V17 experiment profiles; no new robot or model operation.

PoS uses ProgressLite directly. Fusion uses the existing OpenVL/PoS bridge.
The fixed reminders append only to the executor's instruction prompt, for every pair.
"""
from __future__ import annotations

import copy
import hashlib

from .minimal_fusion import MinimalFusionHarness, validate_options as validate_fusion
from .progress_lite import ProgressLiteHarness, validate_options as validate_pos
from .static_rule_reminders import STATIC_RULES

KIND = 'v17_ablation'
PROFILES = {'pos', 'fusion', 'next_action'}
ALLOWED = {'kind', 'profile', 'pos', 'openvl', 'static_rules', 'action_focus', 'reliability',
           'sam3_grasp', 'instance_geometry', 'operation_assistance',
           'mug_active_view', 'mug_restage', 'mug_execution', 'mug_match_motion_target',
           'interaction_perception', 'interaction_recovery', 'scene_adaptation', 'interaction_loop', 'interaction_selection_scope', 'grasp_approach_arms',
           'prepared_candidate_handoff', 'gaph',
           'part_weights', 'part_dinov2_assets', 'part_dinov2_device', 'correspondence_backend', 'temporal_tracking', 'active_perception', 'outcome_verification', 'task_relations', 'instruction_grounding',
           'precision_execution', 'precision_active_view', 'contact_execution', 'legacy_feedback', 'surface_contact_xy', 'press_cycle_gate', 'pixel_height_recheck', 'ordered_contacts', 'reachable_contact_strokes', 'guarded_contact_strokes', 'contact_speed_schedule', 'ordered_transport', 'rgb3d_localization', 'rgb3d_closed_loop'}


def effective_config(config):
    """Translate explicit switches into an existing harness configuration."""
    if config['profile'] == 'pos':
        return {'kind': 'pos_progress_lite', **copy.deepcopy(config.get('pos', {}))}
    return {
        'kind': 'minimal_fusion', 'pos': copy.deepcopy(config.get('pos', {})),
        'openvl': copy.deepcopy(config['openvl']), 'dependency_mode': 'off',
        'observation_scope': 'next_action' if config['profile'] == 'next_action' else 'baseline',
        'action_focus': {'enabled': config.get('action_focus', False)},
        'reliability': {'enabled': config.get('reliability', False)},
    }


def validate_options(config):
    if not isinstance(config, dict) or config.get('kind') != KIND or set(config) - ALLOWED:
        raise ValueError('unknown V17 ablation option')
    if config.get('profile') not in PROFILES:
        raise ValueError('profile must be pos, fusion or next_action')
    if 'gaph' in config:
        from .adaptive_perception import Options

        Options.parse(config['gaph'])
        incompatible = ('sam3_grasp', 'instance_geometry', 'interaction_loop', 'active_perception',
                        'temporal_tracking', 'correspondence_backend', 'part_dinov2_assets',
                        'part_weights', 'precision_execution')
        if config['profile'] != 'fusion' or any(config.get(key) for key in incompatible):
            raise ValueError('GAPH requires fusion without the other perception or grasp controllers')
    for name in ('static_rules', 'action_focus', 'reliability', 'outcome_verification', 'sam3_grasp', 'instance_geometry', 'operation_assistance',
                 'mug_active_view', 'mug_restage', 'mug_execution', 'mug_match_motion_target',
                 'interaction_perception', 'interaction_recovery', 'scene_adaptation', 'interaction_loop',
                 'prepared_candidate_handoff',
                 'task_relations', 'instruction_grounding', 'precision_execution', 'precision_active_view', 'contact_execution', 'legacy_feedback',
                 'surface_contact_xy', 'press_cycle_gate', 'pixel_height_recheck', 'ordered_contacts', 'reachable_contact_strokes', 'guarded_contact_strokes', 'contact_speed_schedule', 'ordered_transport', 'rgb3d_localization', 'rgb3d_closed_loop'):
        if type(config.get(name, False)) is not bool:
            raise ValueError(name + ' must be boolean')
    if not isinstance(config.get('pos', {}), dict) or 'kind' in config.get('pos', {}):
        raise ValueError('pos must contain ProgressLite options without kind')
    if 'part_weights' in config and (config['profile'] != 'fusion' or not isinstance(config['part_weights'], str) or not config['part_weights'].strip()):
        raise ValueError('part_weights requires the fusion profile and a local model directory')
    if 'part_dinov2_assets' in config:
        assets = config['part_dinov2_assets']
        if config['profile'] != 'fusion' or not isinstance(assets, str) or not assets.strip():
            raise ValueError('part_dinov2_assets requires the fusion profile and a local asset directory')
    if 'correspondence_backend' in config and (config['correspondence_backend'] not in ('legacy', 'roma')
            or config.get('active_perception') is None):
        raise ValueError('correspondence_backend requires generic active_perception and legacy/roma')
    if type(config.get('temporal_tracking', False)) is not bool or (config.get('temporal_tracking')
            and config.get('active_perception') is None):
        raise ValueError('temporal_tracking must be boolean and requires active_perception')
    if 'part_dinov2_device' in config and (not (config.get('part_dinov2_assets') or config.get('correspondence_backend') == 'roma') or
                                         config['part_dinov2_device'] not in ('cpu', 'cuda')):
        raise ValueError('part_dinov2_device requires DINOv2 assets or RoMa and cpu/cuda')
    if 'active_perception' in config:
        from .active_perception import validate_options as validate_perception
        validate_perception(config['active_perception'])
        if not config.get('interaction_loop'):
            raise ValueError('active_perception requires interaction_loop')
    if (config.get('task_relations') or config.get('instruction_grounding')) and config['profile'] == 'pos':
        raise ValueError('task_relations requires an OpenVL fusion profile')
    if config.get('outcome_verification') and config['profile'] == 'pos':
        raise ValueError('outcome_verification requires an OpenVL fusion profile')
    if config.get('sam3_grasp') and config['profile'] == 'pos':
        raise ValueError('sam3_grasp requires an OpenVL fusion profile')
    if config.get('mug_active_view') and not config.get('outcome_verification'):
        raise ValueError('mug_active_view requires outcome_verification')
    if config.get('mug_restage') and not config.get('mug_active_view'):
        raise ValueError('mug_restage requires mug_active_view')
    if config.get('mug_execution') and not config.get('mug_active_view'):
        raise ValueError('mug_execution requires mug_active_view')
    if config.get('mug_match_motion_target') and not config.get('mug_execution'):
        raise ValueError('mug_match_motion_target requires mug_execution')
    if config.get('interaction_recovery') and (not config.get('outcome_verification') or config.get('mug_active_view')):
        raise ValueError('interaction_recovery requires outcome_verification and excludes the mug experiment')
    if config.get('interaction_perception') and (not config.get('outcome_verification') or config.get('profile')=='pos'
                                               or config.get('interaction_recovery') or config.get('mug_active_view')):
        raise ValueError('interaction_perception requires RGB outcome verification and excludes recovery controllers')
    if config.get('scene_adaptation') and not config.get('interaction_recovery'):
        raise ValueError('scene_adaptation requires interaction_recovery')
    if config.get('operation_assistance') and (not config.get('scene_adaptation') or config.get('interaction_loop')):
        raise ValueError('operation_assistance requires scene_adaptation and excludes interaction_loop')
    if config.get('interaction_loop'):
        if not all(config.get(key) for key in ('scene_adaptation', 'interaction_recovery',
                                              'precision_execution', 'precision_active_view', 'contact_execution')):
            raise ValueError('interaction_loop requires the complete precision and recovery configuration')
        if any(config.get(key) for key in ('ordered_contacts', 'ordered_transport', 'mug_active_view',
                                           'task_relations', 'part_weights',
                                           'rgb3d_closed_loop')):
            raise ValueError('interaction_loop is the sole action coordinator; incompatible task/geometry controllers')
        if config.get('part_dinov2_assets') and 'active_perception' not in config:
            raise ValueError('DINOv2 with interaction_loop requires explicit active_perception configuration')
    if 'interaction_selection_scope' in config and (not config.get('interaction_loop') or
            config['interaction_selection_scope'] not in ('specific', 'any_matching')):
        raise ValueError('interaction_selection_scope requires an interaction loop and an explicit selection scope')
    if config.get('prepared_candidate_handoff') and not config.get('interaction_loop'):
        raise ValueError('prepared_candidate_handoff requires interaction_loop')
    if 'grasp_approach_arms' in config:
        arms = config['grasp_approach_arms']
        if (not config.get('interaction_loop') or not isinstance(arms, list) or not 1 <= len(arms) <= 2
                or any(arm not in ('left', 'right') for arm in arms) or len(set(arms)) != len(arms)):
            raise ValueError('grasp_approach_arms requires interaction_loop and a list of distinct allowed arms')
    if config.get('precision_execution') and not config.get('outcome_verification'):
        raise ValueError('precision_execution requires outcome_verification')
    if config.get("rgb3d_closed_loop") and not config.get("rgb3d_localization"):
        raise ValueError("rgb3d_closed_loop requires rgb3d_localization")
    if config.get("rgb3d_localization") and not config.get("contact_execution"):
        raise ValueError("rgb3d_localization requires contact_execution")
    if config.get("contact_speed_schedule") and not config.get("guarded_contact_strokes"):
        raise ValueError("contact_speed_schedule requires guarded_contact_strokes")
    if config.get("guarded_contact_strokes") and not config.get("reachable_contact_strokes"):
        raise ValueError("guarded_contact_strokes requires reachable_contact_strokes")
    if config.get("reachable_contact_strokes") and not config.get("ordered_contacts"):
        raise ValueError("reachable_contact_strokes requires ordered_contacts")
    if config.get("ordered_transport") and config.get("ordered_contacts"):
        raise ValueError("select one ordered controller per experiment")
    if config.get("ordered_transport") or config.get("ordered_contacts") or config.get("press_cycle_gate") or config.get("pixel_height_recheck"):
        if not config.get("contact_execution") or config.get("legacy_feedback"):
            raise ValueError("press verification requires RGB contact execution")
    if config.get('surface_contact_xy') and not config.get('contact_execution'):
        raise ValueError('surface_contact_xy requires contact_execution')
    if config.get('contact_execution') and not config.get('precision_execution'):
        raise ValueError('contact_execution requires precision_execution')
    if config.get('precision_active_view') and not config.get('precision_execution'):
        raise ValueError('precision_active_view requires precision_execution')
    if config['profile'] == 'pos':
        if 'openvl' in config or config.get('action_focus', False) or config.get('reliability', False):
            raise ValueError('pos control must not enable OpenVL, V15 focus or V15 reliability')
        validate_pos(effective_config(config))
    else:
        if not isinstance(config.get('openvl'), dict) or config['openvl'].get('enabled') is not True:
            raise ValueError('fusion profiles require explicit openvl.enabled=true')
        if config['profile'] == 'next_action' and config.get('action_focus', False):
            raise ValueError('test V15 focus separately from the next_action prompt')
        validate_fusion(effective_config(config))


class _StaticRules:
    def __init__(self, *args, static_rules=False, **kwargs):
        self.static_rules_enabled = static_rules
        super().__init__(*args, **kwargs)

    def prompt(self):
        base = super().prompt()
        return base + '\n' + STATIC_RULES if self.static_rules_enabled else base


class _PoSControl(_StaticRules, ProgressLiteHarness):
    pass


class _FusionControl(_StaticRules, MinimalFusionHarness):
    outcome_verification = None
    precision_execution = None
    sam3_grasps = None
    mug_staging = None
    mug_restage = False
    mug_execution = None
    interaction_recovery = None
    interaction_observer = None
    _completion_observation_pending = None
    _completion_observation_used = False

    def after_tool(self, name, result, records):
        phase = (self.current_step or {}).get('phase')
        result = super().after_tool(name, result, records)
        loop = getattr(self.interaction_recovery, 'loop', None)
        state = getattr(loop, 'current', None)
        followup = self._completion_observation_pending
        if followup:
            (args, finish), interaction = followup
            observation = name != 'python' or phase in ('observe', 'verify')
            if (self.kit.finish is not None or state is None or state.reference != interaction
                    or (not observation and any(r.stateful for r in records))):
                self._completion_observation_pending = None
            elif observation and any(e.get('type') == 'image' and e.get('sequence') == self.sequence
                    and e.get('current_eligible') and e.get('motion_epoch') == self.motion_epoch
                    for e in self.evidence.values()):
                self._completion_observation_pending = None
                self._completion_observation_used = True
                result.result['completion_review'] = self.execute_finish(args, finish).result
                self._log('interaction_completion_recheck', interaction=interaction,
                          evidence_id=f'obs-{self.sequence}')
        if (name == 'python' and state is not None and state.terminal_reached
                and not self.completion_pending() and self.kit.finish is None):
            self._completion_observation_used = False
            pending = self.execute_finish({'status': 'success', 'summary':
                'Local interaction reports its requested relation; review every original task obligation using the registered before/after evidence.'}, self.kit._finish)
            result.result['completion_review'] = pending.result
            self._log('interaction_completion_requested', interaction=state.reference,
                      evidence_id=f'obs-{self.sequence}')
        return result

    def before_request(self, model_call):
        final = self.completion_pending()
        pending = getattr(self, '_progress_pending_finish', None)
        context = super().before_request(model_call)
        loop = getattr(self.interaction_recovery, 'loop', None)
        if final and self.kit.finish is None and loop is not None and loop.current is not None:
            loop.current.terminal_reached = False
            if (pending and not self._completion_observation_used
                    and getattr(self, 'completion_review_received', False)
                    and getattr(self, 'last_completion', {}).get('status') == 'unknown'):
                self._completion_observation_pending = (pending, loop.current.reference)
                context += ('\nThe runtime will execute one targeted observer move and camera capture '
                            'for this question, then return its evidence to the whole-task audit '
                            'within the existing budget.')
        return context

    def next_observation(self, *, remaining_s, auxiliary_remaining_s):
        """Queue one ordinary Python tool call; the auditor never runs code."""
        pending = self._completion_observation_pending
        loop = getattr(self.interaction_recovery, 'loop', None)
        state = getattr(loop, 'current', None)
        if state is None or self.kit.finish is not None or remaining_s <= 0:
            return None
        if pending:
            if (self._completion_observation_used or state.reference != pending[1]
                    or auxiliary_remaining_s <= 0):
                return None
            self._completion_observation_used = True
            question = (self.directive or {}).get('decision_critical_missing') or self.last_completion['reason']
        else:
            return None
        return {'name':'python', 'arguments':{
            'code':f'print(robo.observe_interaction({question!r}))',
            'step':{'goal':self.active or 'task-root', 'phase':'observe',
                    'expected':'Deliver original camera images from a reachable view of the unresolved relation.',
                    'missing':question[:240], 'change':'Execute the pending observation instead of processing the same image.'}}}

    def prompt(self):
        text = super().prompt()
        if self.outcome_verification is not None:
            from .outcome_verification import PROMPT
            from .phase_tools import PROMPT as phase_prompt

            text += '\n\n' + phase_prompt + '\n\n' + PROMPT
        if self.precision_execution and self.precision_execution.contact_execution:
            text += ("\nFor final contact, pass operation='grasp' or 'press' to robo.move_to. Locate the intended target first. "
                     "For a grasp, close explicitly with set_gripper(CLOSE), short-lift, and read Move.contact_result "
                     "before transport. For a press, inspect Move.contact_result after retreat. "
                     "A confirmed grasp means the selected object moved with the fingers. Empty means the "
                     "target stayed and the fingers closed on nothing; wrong_object means the target stayed "
                     "while the fingers held something else. Unknown calls for observation. "
                     "On empty or wrong_object, resolve the failed grasp before transport. A press needs a down/up cycle. "
                     "After transport and release, verify the task's requested placement or interaction from fresh evidence. "
                     "A successful lift alone does not complete a transfer, stack, or insertion.")
        if self.precision_execution and self.precision_execution.press_cycle_gate:
            text += (" For repeated presses read confirmed_cycles from the retreat contact_result. "
                     "Use that count in your loop. An unconfirmed cycle may already have actuated the target; "
                     "inspect before retrying. Never advance the count from the loop index.")
        if self.sam3_grasps is not None and self.provenance.get("perception_backend") == "upstream_hexashell":
            text += ("\nFor a tabletop pick, use robo.grasp_candidate(binding_id, candidate_number, arm=...) "
                     "after choosing an OpenVL candidate. After `target = robo.locate(...)`, use "
                     "`robo.grasp_instance(target, arm=...)` or pass the exact `target.instance_id`. "
                     "The arm is your preference; read "
                     "which arm and wrist pose the preflight selected. It ranks the reachable grasps after "
                     "checking jaw opening and the open fingers along the path. Use robo.plan_grasp(target, arm=...) "
                     "to inspect candidates without moving. The first ranked candidate is the default; pass "
                     "a returned candidate_id to robo.grasp_instance if you prefer a different one. The tool "
                     "retracts and remeasures on a failed descent, and verifies a 3 cm short lift from new "
                     "camera images. Use the returned measurement and instance_id for retries. If "
                     "needs_observation includes a wrist_view, call hexashell_reobserve(instance_id) first. "
                     "For jaw_clearance_uncertain, get another calibrated wrist view of the target "
                     "and remeasure. If the fresh unobstructed measurement still has a small positive gap, "
                     "preview with robo.plan_grasp(target, arm=..., allow_tight=True). To try a returned pose, "
                     "pass its candidate_id and allow_tight=True to robo.grasp_instance. "
                     "Clear the occluding arm when views disagree. "
                     "Continue lifting or carrying only "
                     "after confirmed. On unknown, keep the grasping arm still, improve the view if needed, "
                     "and call robo.verify_grasp(arm). Release and remeasure before a new grasp if "
                     "verification is still inconclusive.")
        elif self.sam3_grasps is not None:
            text += ("\nFor a tabletop pick, ground the target in the current head camera and call "
                     "robo.grasp_candidate(binding_id, candidate_number, arm='left' or 'right'). "
                     "It checks the selected instance at the wrist and ends after a short lift. "
                     "Continue transport only on confirmed. On stationary or unknown, inspect "
                     "the gripper and scene before moving or retrying.")
        if self.mug_execution is not None:
            from .mug_execution import PROMPT

            text += '\n\n' + PROMPT
        elif self.mug_staging is not None:
            from .mug_staging import PROMPT, RESTAGE_PROMPT

            text += '\n\n' + PROMPT.format(restage=RESTAGE_PROMPT if self.mug_restage else '')
        if self.interaction_recovery is not None:
            from .interaction_recovery import PROMPT

            if self.interaction_recovery.operation_assistance:
                text += ('\nNative grasp and place APIs remain the default. A poor precontact view may trigger '
                         'one wrist observation; a verified held object may be restaged if its next path is infeasible. '
                         'At the first transport of a confirmed instance, the controller also asks the existing visual '
                         'model for a next-operation separation constraint and grounds its reference with OpenVL. '
                         'This is bounded to two queries per episode, 30 seconds each; unresolved does not block native motion. '
                         'held_instances in the decision context keeps confirmed identity separate from predicted current pose. '
                         'Select the instance and contact area from the current images. '
                         'robo.select_contact(arm, located_object, pixel_rc=[row,col], camera=camera) binds a visible '
                         'material patch; use its grasp_xyz_m. Omit pixel_rc to keep the native grasp, especially '
                         'when occluded. Pixel selection is only a seed; the controller measures it before contact. '
                         'For a next operation requiring separation from a nearby object, first localize that '
                         'reference in current RGB, then call robo.reserve_clearance(arm, reference_object, '
                         'destination_xyz, pitch=..., yaw=..., roll=...). destination_xyz is the intended FINAL '
                         'OBJECT center, not a transit TCP. Supply the intended final wrist orientation or omit '
                         'it to preserve the current orientation. This binds the facing surface from measured '
                         'geometry; do not invent feature coordinates. It checks the current grasp and can '
                         'restage automatically on the next transport. Ordinary unconstrained transfers need '
                         'no reserve_clearance call. An unresolved result is not a measured constraint. '
                         'Missing lift evidence alone does not request another grasp. Read scene_adaptation if '
                         'the grasp or requested TCP changed.')
            else:
                text += '\n\n' + PROMPT
            if self.interaction_recovery.loop is not None:
                text += ("\nThe generic interaction controller automatically selects and binds the local instruction's "
                         "target and functional features after the initial observation cell. prepare_interaction() can "
                         "inspect its current receipt. Read interaction_loop after each cell: it can replace a "
                         "grasp approach, move an observer, or correct relative alignment. Never replay the old "
                         "Cartesian target after a correction. Use the returned contact.xyz_m and angles_deg "
                         "for a grasp; they describe an approach, not a completed grasp. Keep cells short. "
                         "Unknown feature components call for targeted observation, not a claim of completion.")
                if self.interaction_recovery.loop.prepared_candidate_handoff:
                    text += ("\nWhen interaction_loop returns prepared_candidate, it identifies the selected mask in "
                             "the current frame. Use the receipt's target and, if you need grasp geometry, call "
                             "robo.locate_candidate with its binding_id and candidate_number.")
                arms = getattr(self.interaction_recovery.loop, 'grasp_approach_arms', ())
                if arms:
                    text += (f"\nAllowed arms for this grasp-approach preflight: {', '.join(arms)}. After binding "
                             "the target and before moving, call robo.select_grasp_arm(hover_xyz, preferred=arm, "
                             "pitch=pitch, yaw=yaw, roll=roll, path=path). Use its returned arm for the entire "
                             "grasp and lift. Use the previewed pose and path for the first open-gripper move. A missing arm "
                             "requires a different feasible plan. Verify the grasp using execution feedback.")
            if self.interaction_recovery.scene is not None:
                text += ("\nThe controller may acquire a fresh wrist image before a grasp approach or "
                         "change a verified grasp when the next motion is unreachable. Read scene_adaptation "
                         "and the current state before issuing actions after a changed grasp. "
                         "To verify the height of a released object, open the verified holding gripper "
                         "with set_gripper, withdraw it, then call robo.measure_placed_target(arm). "
                         "It moves a wrist for fresh RGB and reports height only with matched views. "
                         "A measured result includes regrasp_xyz_m and regrasp_angles_deg for reusing "
                         "the verified grasp with the observed position.")
        return text

    def decision_context(self):
        context = super().decision_context()
        if self.outcome_verification is not None:
            context['physical_outcomes'] = self.outcome_verification.handoff()
        if self.precision_execution is not None:
            context['close_approaches'] = self.precision_execution.handoff()
        if self.sam3_grasps is not None:
            context['sam3_grasps'] = list(self.sam3_grasps)
        if self.mug_staging is not None:
            if self.mug_execution is None:
                context['mug_staging'] = list(self.mug_staging.receipts)
            elif self.mug_execution.latest is not None:
                context['mug_execution'] = self.mug_execution.latest
        if self.interaction_recovery is not None and self.interaction_recovery.latest is not None:
            context['interaction_recovery'] = self.interaction_recovery.latest
        if self.interaction_recovery is not None and self.interaction_recovery.operation_assistance:
            context['held_instances'] = self.interaction_recovery.instance_handoff()
        return context

    def execute_python(self, args, execute):
        if self.interaction_observer is not None:
            return super().execute_python(args, lambda code, **options:
                                          self.interaction_observer.execute(execute, code, **options))
        if self.interaction_recovery is not None:
            def execute_with_interaction(code, **options):
                return self.interaction_recovery.execute(execute, code, self.current_step or {}, **options)

            return super().execute_python(args, execute_with_interaction)
        if self.mug_execution is None:
            return super().execute_python(args, execute)
        ledger = self.kit.robo._ledger

        def execute_with_recovery(code, **options):
            before = len(ledger.records)
            result = execute(code, **options)
            goal = (self.current_step or {}).get('goal')
            return self.mug_execution.after_cell(result, ledger.records[before:], goal)

        return super().execute_python(args, execute_with_recovery)


def build_harness(kit, config, task, initial_images=()):
    validate_options(config)
    toolkit = getattr(kit.robo._backend, 'toolkit', None)
    hexashell = getattr(toolkit, 'hexashell_perception', None)
    gaph = 'gaph' in config
    if gaph and hexashell is None:
        raise ValueError('GAPH BACKEND_ERROR: configure the RGB RoboDojo host with HexaShell SAM3')
    if config['profile'] == 'pos':
        cls = _PoSControl
    else:
        from .openvl_routed import OpenVLRoutedAdapter
        visual = config['openvl']
        kit.evidence_adapter = OpenVLRoutedAdapter(
            kit, config=visual['config'], initial_images=initial_images,
            **({'segmenter': hexashell.segmenter} if hexashell is not None else {}),
            ambiguity_score_margin=visual.get('ambiguity_score_margin', .10),
            duplicate_mask_iou=visual.get('duplicate_mask_iou', .90))
        cls = _FusionControl
    # No action wrapper, audit, tool, or auxiliary model call is added by this mixin.
    # Set the prompt switch before initialization in case an inherited init reads it.
    harness = cls(kit, effective_config(config), task, initial_images,
                  static_rules=config.get('static_rules', False))
    harness.provenance['v17_ablation'] = {
        'profile': config['profile'], 'static_rules': harness.static_rules_enabled,
        'static_rules_sha256': hashlib.sha256(STATIC_RULES.encode()).hexdigest(),
        'static_rules_injection': 'executor instruction prompt only; identical suffix across pairs',
        'v15_action_focus': config.get('action_focus', False),
        'v15_reliability': config.get('reliability', False),
        'dependency_mode': 'off', 'same_v17_projection_fix': True,
        'added_model_calls': 0, 'added_sensing_calls': 0, 'added_action_gates': False,
    }
    harness._log('v17_ablation_configured', config=harness.provenance['v17_ablation'])
    if hexashell is not None and not gaph:
        from .hosts.hexashell_perception import bind_planner

        bind_planner(kit, harness)
    if config.get('instance_geometry') or config.get('active_perception') is not None:
        from .interaction_state import InstanceGeometry
        kit.robo._backend.toolkit._primitives.instance_geometry = InstanceGeometry()
        harness.provenance['instance_geometry'] = {'identity': 'bound_mask', 'pose_prior': 'same_observation_only'}
    if gaph:
        from .adaptive_perception import Options, install

        install(kit, harness, hexashell, Options.parse(config['gaph']))
    elif config.get("sam3_grasp") or hexashell is not None:
        from .sam3_grasp import SHORT_LIFT_M, install

        harness.sam3_grasps = install(kit.evidence_adapter, hexashell=hexashell)
        harness.provenance["sam3_grasp"] = {
            "tool": "grasp_candidate",
            "source": "selected OpenVL mask, public RGB and robot state",
            "wrist_check_before_close": True,
            "short_lift_m": SHORT_LIFT_M,
        }
        if hexashell is not None:
            from .hexashell_grasp import SHORT_LIFT_M as HEXASHELL_SHORT_LIFT_M

            harness.provenance["sam3_grasp"].update(
                instance_tool="grasp_instance", preview_tool="plan_grasp",
                source="upstream HexaShell masks and calibration",
                wrist_check_before_close=False, short_lift_m=HEXASHELL_SHORT_LIFT_M,
                preflight="ranked native paths checked with open finger bounds against measured scene",
                retry="retreat and remeasure same instance")
        harness._log("sam3_grasp_configured", **harness.provenance["sam3_grasp"])
    if config.get("part_weights") or config.get("part_dinov2_assets") or config.get('correspondence_backend') == 'roma':
        from .part_grounding import install
        install(kit, harness, config.get("part_weights"), dinov2_assets=config.get("part_dinov2_assets"),
                dinov2_device=config.get('part_dinov2_device', 'cpu'),
                generic_perception=config.get('active_perception') is not None,
                correspondence_backend=config.get('correspondence_backend', 'legacy'))
    if config.get('temporal_tracking'):
        primitives = kit.robo._backend.toolkit._primitives
        primitives.temporal_tracking = True
        primitives.temporal_device = config.get('part_dinov2_device', 'cpu')
        primitives.temporal_event = harness._log
        harness.provenance['temporal_tracking'] = dict(backend='official_cotracker3_online',
            execution='completed_action_clip', geometry='measured_anchor_pnp', max_frames=64,
            state='shared_ObjectState', predicted_occluded_points_are_measurements=False)
    if config.get("outcome_verification"):
        from .outcome_verification import install

        harness.outcome_verification = install(kit)
        harness.provenance["physical_outcome_verification"] = {
            "source": "public RGB feature correspondences and robot state",
            "mode": "advisory verification with optional landmark-bound motion",
            "adds_model_calls": False,
            "adds_optional_observation_tools": True,
        }
        harness._log("outcome_verification_configured",
                     **harness.provenance["physical_outcome_verification"])
    if config.get("precision_execution"):
        from .precision_execution import PrecisionExecution

        harness.precision_execution = PrecisionExecution(
            kit, harness.outcome_verification, active_view=config.get("precision_active_view", False),
            contact_execution=config.get("contact_execution", False), legacy_feedback=config.get("legacy_feedback", False),
            surface_contact_xy=config.get("surface_contact_xy", False),
            press_cycle_gate=config.get("press_cycle_gate", False),
            pixel_height_recheck=config.get("pixel_height_recheck", False),
            allow_semantic_lift=not config.get("part_dinov2_assets"),
        )
        if config.get("rgb3d_localization"):
            from .rgb3d_execution import RGBGeometry
            guard = harness.precision_execution
            guard.rgb3d = RGBGeometry(guard,config.get("rgb3d_closed_loop",False))
            guard.primitives.rgb3d = guard.rgb3d
        harness.provenance["precision_execution"] = {
            "trigger": "native close approach", "source": "public RGB and robot state",
            "checks": ["fresh two-source localization", "bounded lateral correction", "actual TCP arrival"],
            "active_view": config.get("precision_active_view", False),
            "bound_short_lift": config.get("contact_execution", False) and not config.get("legacy_feedback", False),
        }
    if config.get('mug_active_view'):
        from .mug_staging import install

        harness.mug_restage = config.get('mug_restage', False)
        harness.mug_staging = install(kit.evidence_adapter, harness.outcome_verification.phases,
                                      restage=harness.mug_restage)
        harness.provenance['mug_staging'] = {'active_view': True, 'restage': harness.mug_restage}
        if config.get('mug_execution') and 'hang' in task.lower() and 'mug' in task.lower():
            from .mug_execution import MugExecution

            harness.mug_execution = MugExecution(harness.mug_staging, restage=harness.mug_restage,
                                                 match_motion_target=config.get('mug_match_motion_target', False))
            harness.provenance['mug_execution'] = {'trigger': 'Fusion cell boundary', 'extra_model_requests': 0}
    if config.get('interaction_perception'):
        from .interaction_perception import PerceptionFeedback
        harness.interaction_observer = PerceptionFeedback(kit, harness.outcome_verification.phases)
        harness.provenance['interaction_perception'] = {
            'mode':'shadow', 'adds_robot_actions':False, 'planner_feedback':False}
    if config.get('interaction_recovery'):
        from .interaction_recovery import InteractionRecovery

        harness.interaction_recovery = InteractionRecovery(
            kit, harness.outcome_verification.phases, scene_adaptation=config.get('scene_adaptation', False),
            operation_assistance=config.get('operation_assistance', False))
        harness.interaction_recovery.precision = harness.precision_execution
        if config.get('interaction_loop'):
            from .interaction_loop import InteractionLoop
            harness.interaction_recovery.loop = InteractionLoop(
                harness.interaction_recovery, harness.precision_execution, task,
                selection_scope=config.get('interaction_selection_scope', 'specific'),
                active_perception=config.get('active_perception'),
                grasp_approach_arms=config.get('grasp_approach_arms', ()),
                prepared_candidate_handoff=config.get('prepared_candidate_handoff', False))
            harness.provenance['interaction_loop'] = {
                'enabled': True, 'target_source': 'live OpenVL RGB selection',
                'action_coordinator': 'InteractionRecovery', 'model_calls': 'bounded and logged per episode',
                'max_views': 3, 'max_corrections': 3, 'max_restages': 1}
            if 'active_perception' in config:
                harness.provenance['interaction_loop']['active_perception'] = copy.deepcopy(config['active_perception'])
            harness._log('interaction_loop_configured', config=config, provenance=harness.provenance['interaction_loop'])
        harness.provenance['interaction_recovery'] = {'trigger': 'public action feedback', 'extra_model_requests': 0}
    harness.contact_speed_schedule = config.get("contact_speed_schedule", False)
    harness.guarded_contact_strokes = config.get("guarded_contact_strokes", False)
    harness.reachable_contact_strokes = config.get("reachable_contact_strokes", False)
    harness.ordered_transport = config.get("ordered_transport",False)
    harness.ordered_contacts = config.get("ordered_contacts", False)
    if config.get("instruction_grounding"):
        from .instruction_grounding import install
        install(kit, harness)
    if config.get("task_relations"):
        from .task_relations import install
        install(kit, harness)
        harness.provenance["task_relations"] = {"source": "head RGB", "optional": True,
                                                "model_calls_per_request": 1}
    return harness
