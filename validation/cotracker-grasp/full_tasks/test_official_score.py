import importlib.util,json
from pathlib import Path
spec=importlib.util.spec_from_file_location('full_official_score',Path(__file__).with_name('official_score.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_partial_local_success_and_model_finish_cannot_become_full_success(tmp_path):
 root=tmp_path/'pair';episode=root/'stack-s0/simple';episode.mkdir(parents=True)
 (root/'protocol.json').write_text(json.dumps(dict(cases={'stack':['stack_blocks',46,1200,'official']})))
 result=episode/'bench/eval_result/run/_result.json';result.parent.mkdir(parents=True)
 result.write_text(json.dumps(dict(details={'0':dict(layout_id=46,success=False,score=15)})))
 row=m.apply_official_score(dict(completed=True,valid_episode=True,reported_finish=dict(status='success')),episode,'stack')
 assert row['completed'] is False and row['false_success_claim'] is True and row['official_score']==15
 assert row['valid_episode'] is True and row['physically_verified_finish'] is False
 # The caller supplies identity columns; scorer output must compose without duplicates.
 assert dict(task='stack_blocks',layout=46,**row)['layout']==46


def test_missing_or_wrongly_typed_official_result_is_not_a_success(tmp_path):
 assert m.official_result(tmp_path,46)['official_success'] is None
 f=tmp_path/'bench/eval_result/run/_result.json';f.parent.mkdir(parents=True)
 f.write_text(json.dumps(dict(details={'0':dict(layout_id=46,success='false',score=100)})))
 assert m.official_result(tmp_path,46)['official_result_valid'] is False
 f.write_text(json.dumps(dict(details={'0':dict(layout_id=46,success=True,score=100)})))
 assert m.official_result(tmp_path,46)['official_success'] is True


def test_malformed_official_result_is_invalid_instead_of_crashing(tmp_path):
 f=tmp_path/'bench/eval_result/run/_result.json';f.parent.mkdir(parents=True)
 for text in ['{', '[]', '{"details":null}', '{"details":{"0":null}}']:
  f.write_text(text)
  assert m.official_result(tmp_path,46)['official_result_valid'] is False
