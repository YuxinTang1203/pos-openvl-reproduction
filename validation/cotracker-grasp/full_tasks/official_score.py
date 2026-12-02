"""Post-exit official full-task scoring. Never substitute single-instance success."""
import hashlib,json
from pathlib import Path


def official_result(episode,layout):
    episode=Path(episode)
    files=list((episode/'bench/eval_result').rglob('_result.json'))
    if len(files)!=1:return dict(official_result_valid=False,official_success=None,official_score=None,official_error='missing_or_multiple_official_results')
    path=files[0]
    try:data=json.loads(path.read_text())
    except (OSError,json.JSONDecodeError):
        return dict(official_result_valid=False,official_success=None,official_score=None,official_error='unreadable_official_result')
    details=data.get('details') if isinstance(data,dict) else None
    if not isinstance(details,dict):
        return dict(official_result_valid=False,official_success=None,official_score=None,official_error='missing_or_invalid_layout_detail')
    matches=[x for x in details.values() if isinstance(x,dict) and x.get('layout_id')==layout]
    if len(matches)!=1 or type(matches[0].get('success')) is not bool:
        return dict(official_result_valid=False,official_success=None,official_score=None,official_error='missing_or_invalid_layout_detail')
    detail=matches[0]
    return dict(official_result_valid=True,official_success=detail['success'],official_score=detail.get('score'),
                official_error=None,official_result=str(path),official_result_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def apply_official_score(result,episode,case):
    protocol=json.loads((Path(episode).parents[1]/'protocol.json').read_text())
    task,layout,*_=protocol['cases'][case]
    official=official_result(episode,layout)
    result=dict(result,**official)
    result['local_diagnostic_completed']=result.get('completed')
    result['completed']=official['official_success'] is True
    result['completion_basis']='official_full_task_predicate'
    result['physically_verified_finish']=bool(result['completed'] and (result.get('reported_finish') or {}).get('status')=='success')
    result['false_success_claim']=bool(not result['completed'] and (result.get('reported_finish') or {}).get('status')=='success') if official['official_result_valid'] else None
    result['correctly_confirmed_and_stopped']=None
    result['physical_steps_after_terminal']=None
    result['valid_episode']=bool(result.get('valid_episode') and official['official_result_valid'])
    return result
