"""Post-exit full-task success and verifier accuracy, with explicit coverage."""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path


def runtime_diagnostics(episode):
    """Inspect post-exit public logs; keep official failures in the denominator."""
    episode=Path(episode); path=episode/'result.json'
    result=json.loads(path.read_text()) if path.exists() else {}
    requests=[]
    events=episode/'openai_events.jsonl'
    if events.exists():
        for line in events.read_text().splitlines():
            try: event=json.loads(line)
            except json.JSONDecodeError: continue
            if event.get('type')=='request':requests.append(event)
    last=requests[-1] if requests else {}
    terminal_timeout=bool(result.get('openai_returncode') not in (None,0) and
        last.get('ok') is False and 'TimeoutError' in str(last.get('error','')))
    return dict(status=result.get('status'),reason=result.get('reason'),tool_turns=result.get('tool_turns'),
        openai_returncode=result.get('openai_returncode'),
        env_steps=result.get('env_steps'),terminal_request_timeout=terminal_timeout,
        last_request_error=last.get('error') if last.get('ok') is False else None)


def verification(rows,layer):
    counts=Counter();reasons=Counter();invoked=0;fallback=0
    for row in rows:
        truth=row.get('truth','unscored')
        motion=row.get('selected_motion') or {}
        if layer=='trajectory':
            # appearance_motion is only invoked when point_motion was unknown.
            fallback+=bool('appearance' in motion)
            prediction='unknown' if 'appearance' in motion else motion.get('status','unknown')
            invoked+=bool('flow_trace' in motion or 'tracking_seconds' in motion)
            if prediction=='unknown':reasons[motion.get('reason') or ('appearance_fallback' if 'appearance' in motion else 'no_decisive_trajectory')]+=1
        else:
            prediction=row.get('status','unknown')
        if truth not in ('carried','stationary','other_motion'):
            counts['unscored']+=1;continue
        counts['scored']+=1;counts['truth_'+truth]+=1
        if prediction not in ('confirmed','stationary'):
            counts['unknown']+=1;continue
        counts['decisive']+=1
        correct=(prediction=='confirmed' and truth=='carried') or (prediction=='stationary' and truth=='stationary')
        counts['correct_decisive' if correct else 'incorrect_decisive']+=1
        if prediction=='confirmed':counts['TP' if truth=='carried' else 'FP']+=1
        elif truth=='carried':counts['FN_stationary']+=1
        elif truth=='other_motion':counts['incorrect_stationary']+=1
    def ratio(n,d):return counts[n]/counts[d] if counts[d] else None
    denominator=counts['TP']+counts['FP']
    return dict(counts=dict(counts),confirmation_precision=counts['TP']/denominator if denominator else None,
        positive_confirmation_coverage=ratio('TP','truth_carried'),selective_accuracy=ratio('correct_decisive','decisive'),
        unknown_rate=ratio('unknown','scored'),tracker_invocations=invoked if layer=='trajectory' else None,
        appearance_fallbacks=fallback if layer=='trajectory' else None,unknown_reasons=dict(reasons))


def summarize(root):
    protocol=json.loads((root/'suite-protocol.json').read_text())
    episodes=[];groups=defaultdict(list)
    for path in sorted((root/'outputs').glob('*/*/*/scored.json')):
        row=json.loads(path.read_text());row['runtime_diagnostics']=runtime_diagnostics(path.parent);episodes.append(row)
        groups[row['task'],row['mode']].append(row)
    metrics=[]
    for (task,mode),rows in sorted(groups.items()):
        valid=[r for r in rows if r.get('valid_episode') and r.get('official_result_valid')]
        feedback=[f for r in valid for f in (r.get('identity_scoring') or {}).get('rgb_feedback',[])]
        metrics.append(dict(task=task,backend='LK' if mode=='prior' else 'CoTracker3',completed_episodes=len(rows),valid_episodes=len(valid),
            official_successes=sum(r['official_success'] is True for r in valid),
            official_success_rate=sum(r['official_success'] is True for r in valid)/len(valid) if valid else None,
            false_success_claims=sum(r.get('false_success_claim') is True for r in valid),
            terminal_request_timeouts=sum(r['runtime_diagnostics']['terminal_request_timeout'] for r in valid),
            official_scores=[r.get('official_score') for r in valid],
            policy_wall_s=[r.get('policy_wall_s') for r in valid],
            trajectory=verification(feedback,'trajectory'),overall_grasp=verification(feedback,'overall'),
            explicit_lifts=sum(len((r.get('identity_scoring') or {}).get('explicit_lifts',[])) for r in valid),
            lifts_without_rgb=sum((r.get('identity_scoring') or {}).get('explicit_lifts_without_rgb',0) for r in valid)))
    by_case=defaultdict(dict)
    for row in episodes:by_case[row['case']][row['mode']]=row
    pairs=[]
    for case,rows in sorted(by_case.items()):
        if set(rows)!=set(('prior','simple')):continue
        if not all(r.get('valid_episode') for r in rows.values()):continue
        pairs.append(dict(case=case,task=rows['prior']['task'],layout=rows['prior']['layout'],
            lk_success=rows['prior']['official_success'],cotracker_success=rows['simple']['official_success'],
            lk_score=rows['prior']['official_score'],cotracker_score=rows['simple']['official_score']))
    return dict(scope=protocol['scope'],expected_episodes=2*len(protocol['cases']),completed_episodes=len(episodes),matched_pairs=pairs,
        task_metrics=metrics,episodes=episodes,limitations=[
            'Only two layouts per task; percentages are pilot counts, not stable population estimates.',
            'Verification metrics cover only evaluator-adjudicable short-lift windows, not pointwise tracking, general 3D geometry, or all perception.',
            'Motion truth concerns the spatially bound instance; it does not establish language-query object identity accuracy.',
            'If observed motion windows contain no negatives, correct positive confirmations cannot establish a natural-failure false-positive rate.',
            'Unknown and unscored coverage are reported separately; absent/ambiguous feedback is not silently scored correct.',
            'Trajectory metrics treat appearance fallback as unknown and report overall grasp verification separately.',
            'Different actions and object-motion prevalence may occur despite matching initial conditions and best-effort model seeds.',
            'No claimed backend effect is supported for tasks with no tracker invocation.'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root),ensure_ascii=False,indent=2)+'\n')
