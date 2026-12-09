"""V8 failed on declared lengths/extra fields; expose constraints before generation."""
import copy
import json

import pytest

from tests.test_composite_harness import setup
from tests.test_composite_accepted_review import review
from tests.test_pos_harness import Script


@pytest.mark.parametrize('role', ['pos_belief', 'pos_repair', 'pos_sentinel'])
def test_contract_is_derived_from_live_role_schema_without_touching_evidence(robo, tmp_path, role):
    kit = setup(robo, tmp_path, visual=False)
    h = kit.general_harness
    before = copy.deepcopy(h.belief)
    contract = json.loads(h.response_contract(role).split('COMPOSITE_RESPONSE_CONTRACT\n')[1])
    assert contract['role'] == role
    assert contract['constraints']['payload']['required'] == h.response_schema(role)['required']
    assert contract['constraints']['payload']['additionalProperties'] is False
    if role == 'pos_sentinel':
        assert contract['constraints']['payload.directive.next_step']['maxLength'] == 400
    else:
        assert 'maxLength' not in contract['constraints'].get('payload.achievement[].target', {})
    assert len(h.response_contract(role)) < 5000
    assert h.belief == before


def test_contract_follows_schema_changes_instead_of_hardcoded_limits(robo, tmp_path, monkeypatch):
    h = setup(robo, tmp_path, visual=False).general_harness
    original = h.response_schema

    def changed(role):
        schema = original(role)
        schema['properties']['directive']['properties']['next_step']['maxLength'] = 123
        return schema

    monkeypatch.setattr(h, 'response_schema', changed)
    contract = json.loads(h.response_contract('pos_sentinel').split('COMPOSITE_RESPONSE_CONTRACT\n')[1])
    assert contract['constraints']['payload.directive.next_step']['maxLength'] == 123


def test_long_unfinished_requirement_is_retained_without_blocking_audit(robo, tmp_path):
    h = setup(robo, tmp_path, visual=False).general_harness
    candidate = copy.deepcopy(h.belief)
    target = 'Keep the selected instance held and verify its relation using the source images. ' * 6
    candidate['achievement'][0]['target'] = target.strip()
    script = Script(candidate, review())
    h.before_request(script)
    assert h.last_status == 'committed'
    assert h.belief['achievement'][0]['target'] == target.strip()
    assert len(script.calls) == 2


def test_extra_report_fields_remain_rejected_without_host_rewrite(robo, tmp_path):
    h = setup(robo, tmp_path, visual=False).general_harness
    h.options['repair_attempts'] = 0
    report = review()
    report['progress_reason_note'] = 'Not declared by the original schema.'
    original = copy.deepcopy(report)
    belief = copy.deepcopy(h.belief)
    script = Script(copy.deepcopy(h.belief), report)
    h.before_request(script)
    assert h.last_status == 'audit_rejected'
    assert h.revision == 0 and h.belief == belief and report == original
    assert all('COMPOSITE_RESPONSE_CONTRACT' in call['prompt'] for call in script.calls)


def test_long_advice_is_bounded_without_changing_the_audit_or_original_report(robo, tmp_path):
    h = setup(robo, tmp_path, visual=False).general_harness
    report = review()
    report['directive']['next_step'] = 'Observe the current relation. ' * 30
    original = copy.deepcopy(report)
    h.before_request(Script(copy.deepcopy(h.belief), report))
    assert h.last_status == 'committed' and h.revision == 1
    assert report == original
    assert len(h.directive['next_step']) == 400
    assert h.directive['next_step'].endswith('…')


@pytest.mark.parametrize('field,value', [('mode','invalid'), ('goal_id','x'*161), ('next_step',42)])
def test_advice_normalization_does_not_coerce_semantic_fields(robo, tmp_path, field, value):
    h = setup(robo, tmp_path, visual=False).general_harness
    h.options['repair_attempts'] = 0
    report = review()
    report['directive'][field] = value
    h.before_request(Script(copy.deepcopy(h.belief), report))
    assert h.last_status == 'audit_rejected'
