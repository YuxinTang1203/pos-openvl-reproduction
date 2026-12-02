import importlib.util,json
from pathlib import Path
spec=importlib.util.spec_from_file_location('completion_score',Path(__file__).with_name('score_completion_replay.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_schema_failure_is_not_a_successfully_rejected_negative(tmp_path):
    (tmp_path/'comparison.json').write_text(json.dumps(dict(rows=[dict(id='case-0',approved=False,status='candidate_rejected',review=dict(completion=dict(status='unknown')),model_calls=1)])))
    (tmp_path/'evaluator-mapping.json').write_text(json.dumps([dict(id='case-0',condition='release')]))
    labels=tmp_path/'labels.json';labels.write_text(json.dumps(dict(samples=[dict(id='release',label='dropped')])))
    (tmp_path/'case-0').mkdir()
    (tmp_path/'case-0/calls.jsonl').write_text(json.dumps(dict(role='pos_belief',response={},form='tool'))+'\n')
    result=module.summarize(tmp_path,labels)
    assert result['valid_audits']==0 and result['correct']==0
