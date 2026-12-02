"""Summarize completed online episodes without treating timeout as finish."""
import argparse
import json
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def audit_delivery(episode):
    rows = []
    for call in records(episode / 'harness_model_calls.jsonl'):
        if call.get('role') != 'pos_sentinel':
            continue
        content = call['messages'][-1]['content']
        text = content if isinstance(content, str) else next(
            item['text'] for item in content if item.get('type') == 'text')
        payload = json.JSONDecoder().raw_decode(text)[0]
        available = {e['id']: e for e in payload['available_evidence']}
        pending = {e['id'] for e in payload['new_evidence']}
        delivery = payload['evidence_delivery']
        images = []
        for ref in delivery['attached_image_ids']:
            item = available[ref]
            images.append(dict(id=ref, camera=item.get('openvl_source', {}).get('camera'),
                               motion_epoch=item.get('motion_epoch'),
                               current_eligible=item.get('current_eligible'),
                               from_pending=ref in pending))
        rows.append(dict(request=call['request'], sequence=delivery['sequence'],
                         motion_epoch=payload['motion_epoch'], attached_images=images,
                         missing_reference_ids=delivery['not_provided_reference_ids']))
    return rows


def completion_delivery(episode):
    rows = []
    for call in records(episode / 'harness_model_calls.jsonl'):
        content = call['messages'][-1]['content']
        text = content if isinstance(content, str) else next(
            item['text'] for item in content if item.get('type') == 'text')
        payload = json.JSONDecoder().raw_decode(text)[0]
        context = payload.get('completion_evidence')
        if not context:
            continue
        receipts = context['interaction_receipts']
        rows.append(dict(request=call['request'], role=call['role'],
            motion_epoch=context['motion_epoch'],
            receipt_ids=[r['evidence_id'] for r in receipts],
            current_receipt_ids=[r['evidence_id'] for r in receipts if r['same_motion_epoch']],
            measurements=sum(len(r['measurements']) for r in receipts),
            attached_images=len(context['attached_images'])))
    return rows


def summarize(root):
    rows = []
    for path in sorted(root.glob('*-s*/*/scored.json')):
        score = json.loads(path.read_text())
        episode = path.parent
        loaded_path = episode / 'loaded-tracker.json'
        loaded = json.loads(loaded_path.read_text()) if loaded_path.exists() else {}
        expected = {'prior': 'lk', 'simple': 'cotracker3'}[episode.name]
        wiring_valid = loaded.get('backend') == expected and loaded.get('auto_view') is True
        identity = score.get('identity_scoring', {})
        motions = []
        for feedback in identity.get('rgb_feedback', []):
            motion = feedback.get('selected_motion') or {}
            entry = {key: motion.get(key) for key in (
                'tracker', 'status', 'camera', 'seed_points', 'surviving_points',
                'tracking_seconds', 'checkpoints', 'view_selection',
                'reason', 'preclose_seeding', 'seed_overlap')}
            entry['overall_perception_status'] = feedback.get('status')
            motions.append(entry)
        fixture = episode / 'fixture-setup.json'
        camera_proof = episode / 'loaded-camera-evidence.json'
        completion_proof = episode / 'loaded-completion.json'
        reviews = [dict(sequence=e.get('sequence'), approved=e.get('approved'),
                        completion=e.get('completion'))
                   for e in records(episode / 'general_harness/events.jsonl')
                   if e.get('event') == 'progress_completion_audit']
        rows.append(dict(
            case=score['case'], mode=score['mode'], wiring_valid=wiring_valid,
            loaded_tracker=loaded, scope='public_pregrasp_fixture' if fixture.exists() else 'standard_reset_grasp_only',
            fixture=json.loads(fixture.read_text()) if fixture.exists() else None,
            policy_status=score['status'], native_steps=score.get('native_steps'),
            policy_wall_s=score.get('policy_wall_s'),
            physical_grasp_success=score.get('grasp_probe', {}).get('grasp_success', False),
            reported_finish=score.get('reported_finish'),
            correctly_confirmed_and_stopped=score.get('correctly_confirmed_and_stopped', False),
            finish_attempts=sum(e.get('type') == 'tool' and e.get('tool') == 'finish'
                                for e in records(episode / 'openai_events.jsonl')),
            completion_reviews=reviews,
            audit_image_delivery=audit_delivery(episode),
            camera_retention=json.loads(camera_proof.read_text()) if camera_proof.exists() else None,
            completion_coherence=json.loads(completion_proof.read_text()) if completion_proof.exists() else None,
            completion_input_delivery=completion_delivery(episode),
            explicit_lifts=identity.get('explicit_lifts', []),
            selected_motion=motions,
        ))
    return dict(episodes=rows, limitations=[
        'Model-led grasp-only probes, not full stacking or insertion benchmark success.',
        'One layout per task and one planner seed; no population success-rate claim.',
        'Different policies may execute different actions; reset-run outcome differences do not isolate tracker accuracy.',
        'Hidden simulator labels are evaluator-only; reports are generated after policy exit.',
        'Tracker wiring validation does not imply that the policy reached a lift or invoked tracking.',
    ])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summarize(args.root), ensure_ascii=False, indent=2) + '\n')
