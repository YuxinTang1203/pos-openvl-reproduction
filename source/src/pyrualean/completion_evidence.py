"""Compact fallible public interaction measurements for completion review."""
import copy
import json

PROMPT = '''
COMPLETION EVIDENCE CONTRACT:
Use the same completion_evidence input for physical identity, movement and image
source accounting. These are public fallible receipts, not evaluator labels.
TCP movement alone does not prove object movement; a bound same-instance motion
receipt and its delivered pixels can support that relation together.
tcp_lift_mm is the robot TCP rise used in a motion hypothesis, not a measured
object height. Distinguish an inferred carried displacement from object depth.
Check conflicting evidence and competing instances explicitly. Occlusion in one camera
alone does not contradict a clear observation in another camera.
When identity is bound and carried motion supports a stable object-to-gripper
relation throughout the interval, measured TCP translation supports INFERRED
object translation for that interval. State the inference and its uncertainty.
Do not demand a second independent depth measurement unless the original task
requires absolute geometry or evidence conflicts with the carried-motion premise.
Relative vertical displacement is not absolute height above a table; do not add
an absolute table-height obligation to a requested short lift. A stationary or
unknown tracking result, or mere point visibility, cannot establish this premise.
Review the original physical obligations. Preserve approximate wording such as
"about"; do not invent exact equality, a new numerical tolerance, depth sensor,
or an all-camera visibility requirement. If the actual measurement/uncertainty
cannot decide the requested relation, keep that specific gap unresolved.
Reporting and invoking finish are output protocol, not additional world changes.
When all requested physical obligations are supported, return empty achievement
and epistemic arrays and active_gap=null. Otherwise retain the actual missing
obligation. A Sentinel completion=satisfied must agree with an accepted candidate
having no unresolved gaps; otherwise request correction, or return unknown or
violated and name the material unresolved obligation. Never clear a gap merely
to obtain success. No gripper flag or tracker status alone certifies completion.
'''.strip()


def motion_receipts(reports):
    rows = []
    for report in reports[-4:]:
        motion = report.get('selected_motion') or {}
        evidence = report.get('evidence') or {}
        checkpoints = copy.deepcopy(motion.get('checkpoints') or [])
        for checkpoint in checkpoints:
            if 'lift_mm' in checkpoint:
                checkpoint['tcp_lift_mm'] = checkpoint.pop('lift_mm')
        rows.append(dict(
            instance_id=report.get('instance_id'), target=report.get('target'),
            arm=report.get('arm'), status=report.get('status'),
            preclose_native_step=report.get('preclose_native_step'),
            after_native_step=report.get('after_native_step'),
            tcp_delta_m=copy.deepcopy(evidence.get('tcp_delta_m')),
            holding=report.get('gripper_holding'),
            motion={k: copy.deepcopy(motion.get(k)) for k in (
                'tracker', 'status', 'reason', 'camera', 'frames', 'seed_points',
                'surviving_points')},
            comparison_images=copy.deepcopy(report.get('comparison_images', [])),
            interpretation='Fallible selected-instance motion estimate; inspect source pixels and conflicts.'))
        rows[-1]['motion']['checkpoints'] = checkpoints
        rows[-1]['motion']['height_scope'] = 'tcp_lift_mm describes robot motion; object transport requires the bound carried-motion hypothesis and pixels.'
    return rows


def review_context(evidence, motion_epoch, shown_ids):
    receipts, images = [], []
    for ref, item in evidence.items():
        if item.get('type') == 'tool':
            try:
                body = json.loads(item.get('text', ''))
            except (ValueError, TypeError):
                continue
            result = body.get('result') if isinstance(body, dict) else None
            rows = result.get('interaction_evidence', []) if isinstance(result, dict) else []
            # Some coordinator paths already deliver the report inside the
            # cell result before the outer recovery wrapper takes reports.
            if not rows and isinstance(result, dict) and isinstance(result.get('interaction_perception'), list):
                rows = motion_receipts(result['interaction_perception'])
            if isinstance(rows, list) and rows:
                receipts.append(dict(evidence_id=ref, motion_epoch=item.get('motion_epoch'),
                    same_motion_epoch=item.get('motion_epoch') == motion_epoch,
                    measurements=copy.deepcopy(rows)))
        elif item.get('type') == 'image' and ref in shown_ids:
            source = item.get('openvl_source') or {}
            images.append(dict(evidence_id=ref, motion_epoch=item.get('motion_epoch'),
                current_eligible=bool(item.get('current_eligible') and item.get('motion_epoch') == motion_epoch),
                source=copy.deepcopy(source), label=item.get('label')))
    return dict(motion_epoch=motion_epoch, interaction_receipts=receipts[-4:],
                attached_images=images, scope='Registered public evidence only; source times unchanged; no success predicate.')


def consistency_issues(report, candidate):
    status = (report.get('completion') or {}).get('status')
    gaps = [g.get('id') for key in ('achievement', 'epistemic') for g in candidate.get(key, [])]
    if status == 'satisfied' and gaps:
        return ['Completion says satisfied but the candidate retains unresolved gaps '
                + ', '.join(str(g) for g in gaps)
                + '. Re-evaluate those obligations from the same evidence: repair only supported gaps, '
                  'or preserve the gap and return unknown/violated. Do not clear unsupported obligations.']
    if status in ('unknown', 'violated') and not gaps:
        return ['Completion is '+status+' but the candidate has no unresolved obligation. '
                'Retain the actual missing physical requirement or decision-critical observation.']
    return []
