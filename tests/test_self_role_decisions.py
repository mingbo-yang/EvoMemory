"""Wire and replay regression for the independent Reviewer and Evolver self-decisions."""
import json

import pytest
from jsonschema import Draft202012Validator

from rsi_paired import v5_role_facts
from rsi_paired.coevolution_roles import INITIAL_REVIEWER, seal_role_decision
from rsi_paired.roles import INITIAL_STRATEGY, _format
from rsi_paired.workflow import ContractError
from tests.test_rsi_coevolution_roles import roles
from tests.test_v54_role_facts import packet, quote


@pytest.mark.parametrize('role,target,policy', [
    ('reviewer', 'diagnose', INITIAL_REVIEWER), ('evolver', 'propose', INITIAL_STRATEGY)])
@pytest.mark.parametrize('update', [True, False])
def test_one_boolean_determines_permitted_revision_and_binds_wire_to_sealed_decision(tmp_path, role, target, policy, update):
    evidence = packet()
    answer = dict(should_update=update, reason='Examine the measured outcome.',
                  expected_effect='Compare candidate behavior.', evidence_ids=['post.review'], checked_facts=[quote(evidence)])
    adapter, calls = roles(tmp_path, lambda *_: answer)
    adapter.role_output_contract = v5_role_facts.ROLE_OUTPUT_CONTRACT
    sealed = adapter.decide_component(role, policy, evidence)
    request, = calls
    body = json.loads(request['messages'][-1]['content'])
    assert body['public_evidence'] == evidence
    assert body['role_output_contract'] == adapter.role_output_contract
    assert 'target_components' not in request['messages'][0]['content']
    schema = request['response_format']['json_schema']['schema']
    assert schema['additionalProperties'] is False
    assert 'target_components' not in schema['properties']
    validator = Draft202012Validator(schema)
    assert validator.is_valid(answer)
    contradictory = dict(answer, target_components=[] if update else [target])
    assert not validator.is_valid(contradictory)
    assert sealed == dict(answer, target_components=[target] if update else [])
    assert seal_role_decision(role, evidence, answer, host_target=True) == sealed
    with pytest.raises(ContractError, match='Invalid'):
        seal_role_decision(role, evidence, contradictory, host_target=True)


def test_historical_wire_and_unambiguous_sealed_decision_remain_reproducible():
    evidence = packet()
    old_schema = _format('reviewer_decide', {'public_evidence': evidence})['json_schema']['schema']
    assert 'target_components' in old_schema['required']
    old = dict(should_update=False, target_components=[], reason='Keep.', expected_effect='Unchanged.',
               evidence_ids=['post.review'], checked_facts=[quote(evidence)])
    assert seal_role_decision('reviewer', evidence, old, host_target=False) == old
    with pytest.raises(ContractError):
        seal_role_decision('reviewer', evidence, dict(old, target_components=['diagnose']), host_target=False)
