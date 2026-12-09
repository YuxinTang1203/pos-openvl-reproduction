"""Inspect completed runs for actual observer execution and delivery to PoS."""
import argparse
import json
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def inspect(episode):
    runtime = records(episode / 'openai_events.jsonl')
    harness = records(episode / 'general_harness/events.jsonl')
    phases = records(episode / 'observation_phases/events.jsonl')
    review_events = [e for e in harness if e.get('event') in (
        'interaction_completion_requested', 'interaction_completion_recheck', 'progress_completion_audit')]
    tools = [e for e in runtime if e.get('type') == 'tool' and
             e.get('call_id', '').startswith('runtime_observation_')]
    links = [e for e in harness if e.get('event') == 'visual_evidence_linked']
    reviews = [e for e in review_events if e['event'] == 'progress_completion_audit']
    sequences = {e['sequence'] for e in review_events if e['event'] == 'interaction_completion_recheck'}
    observer = [e for e in phases if e.get('type') == 'perception_observation' and
                e.get('source') == 'completion_observe']
    reports = [e['report'] for e in phases if e.get('type') == 'interaction_loop' and
               e.get('report', {}).get('reason') in (
                   'completion_observation', 'completion_observation_unavailable')]
    moved_steps = {r['after_native_step'] for r in reports if r.get('moved')}
    return dict(episode=str(episode), runtime_observation_calls=tools,
        observation_effects=observer,
        observation_reports=[{k: r.get(k) for k in (
            'reason', 'question', 'moved', 'observation_reason', 'before_native_step', 'after_native_step')}
            for r in reports],
        review_events=review_events,
        completion_rechecks=len(sequences),
        recheck_image_sources=[dict(sequence=e['sequence'], image_links=e.get('image_links', []))
                               for e in links if e['sequence'] in sequences],
        moved_observation_image_sources=[dict(sequence=e['sequence'], image_links=[
            link for link in e.get('image_links', [])
            if link.get('openvl_source', {}).get('source_step') in moved_steps
            and link.get('openvl_source', {}).get('is_original_camera_frame')])
            for e in links if any(link.get('openvl_source', {}).get('source_step') in moved_steps
                                  for link in e.get('image_links', []))],
        completion_statuses=[e.get('completion', {}).get('status') for e in reviews],
        api_requests=sum(e.get('type') == 'request' for e in runtime),
        api_wait_s=round(sum(e.get('latency_s', 0) for e in runtime if e.get('type') == 'request'), 3),
        scope='Execution-log inspection after policy exit. No evaluation truth enters policy. '
              'Observer motion cost and whole-task review outcome are separate from geometric coverage; '
              'the existing zero-extra-physical-step stop metric remains unchanged.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    rows = [inspect(p.parent) for p in sorted(args.root.glob('*-s0/*/simple/scored.json'))]
    (args.root / 'audit.json').write_text(json.dumps(rows, indent=2))
    print(json.dumps([dict(episode=r['episode'], observer_calls=len(r['runtime_observation_calls']),
                          rechecks=r['completion_rechecks'], completion=r['completion_statuses']) for r in rows]))
