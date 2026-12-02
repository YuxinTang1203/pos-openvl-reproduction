"""Post-exit independent scoring; protocol failure is not a correct rejection."""
import argparse,json
from pathlib import Path


def summarize(root,labels):
    comparison=json.loads((root/'comparison.json').read_text())
    mapping={x['id']:x['condition'] for x in json.loads((root/'evaluator-mapping.json').read_text())}
    truth={x['id']:x['label'] for x in json.loads(labels.read_text())['samples']}
    rows=[]
    for row in comparison['rows']:
        calls=[json.loads(l) for l in (root/row['id']/'calls.jsonl').read_text().splitlines()] if (root/row['id']/'calls.jsonl').exists() else []
        audited=any(c['role']=='pos_sentinel' and c.get('response') is not None and c.get('form') in ('tool','text_json') for c in calls)
        valid=bool(audited and row['status']=='committed' and row.get('review'))
        label=truth[mapping[row['id']]];expected=label=='carried'
        rows.append(dict(id=row['id'],label=label,valid_audit=valid,approved=row['approved'],expected_approval=expected,
            correct=valid and row['approved']==expected,completion=(row.get('review') or {}).get('completion'),model_calls=row['model_calls']))
    return dict(scope='Post-exit physical-label comparison of blind real-model audit replay; not online task success.',rows=rows,
                valid_audits=sum(r['valid_audit'] for r in rows),correct=sum(r['correct'] for r in rows),
                limitations=['One existing layout and one controlled sample per condition.','Negative clips use explicit open/release interventions; natural slips and wrong-instance cases are not covered.','No pointwise tracking ground truth.'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--labels',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.labels),ensure_ascii=False,indent=2)+'\n')
