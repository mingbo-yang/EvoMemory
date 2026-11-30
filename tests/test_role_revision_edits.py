"""Synthetic marked revisions on the ordinary transport, materialization and admission paths."""
import json

import pytest
from jsonschema import Draft202012Validator

from rsi_paired import v5_role_facts
from rsi_paired.coevolution_roles import INITIAL_REVIEWER
from rsi_paired.roles import INITIAL_STRATEGY, _format, policy_instruction
from rsi_paired.workflow import ContractError
from tests.test_rsi_coevolution_roles import roles
from tests.test_v54_role_facts import choice, packet, policy_code, quote


def source_edit(code):
    signature, first, *rest = code.splitlines()
    assert signature == 'def propose(evidence, repairing):' and first.startswith('    ')
    return {'first_statement': first[4:], 'remaining_lines': rest}


def test_source_and_prompt_can_be_edited_independently(tmp_path):
    p = packet()
    output = {'checked_facts': [quote(p)], 'edit': {'source': source_edit(policy_code)}}
    adapter, requests = roles(tmp_path, lambda *_: output)
    adapter.role_output_contract = v5_role_facts.ROLE_OUTPUT_CONTRACT
    adapter.v5_enabled = True
    adapter.set_job(tmp_path/'batch'/'a'/'private')
    revised = adapter.revise_component('evolver', INITIAL_STRATEGY, p, decision=choice(p))
    assert revised['propose'] == {'code': policy_code, 'prompt': INITIAL_STRATEGY['propose']['prompt']}
    assert json.loads(requests[-1]['messages'][1]['content'])['role_output_contract'] == adapter.role_output_contract
    for parent in (revised, INITIAL_STRATEGY):
        output['edit'] = {'prompt': 'Compare a second explanation before assigning an intervention.'}
        adapter.set_job(tmp_path/'batch'/str(len(requests))/'private')
        child = adapter.revise_component('evolver', parent, p, decision=choice(p))
        assert child['propose'] == dict(parent['propose'], prompt=output['edit']['prompt'])
        instruction = policy_instruction(child, dict(p, role_phase='propose', proposal_slot={'index': 1}), False)
        if parent is INITIAL_STRATEGY:
            assert instruction == ''
        else:
            assert '7/10' in instruction


@pytest.mark.parametrize('edit', [{}, {'prompt': ''}, {'source': {'first_statement': '', 'remaining_lines': []}},
                                  {'source': {'first_statement': ' # comment', 'remaining_lines': []}},
                                  {'source': {'first_statement': 'a = 1\nb = 1', 'remaining_lines': []}}])
def test_wire_cannot_express_empty_source_missing_edit_or_old_empty_code_reply(edit):
    p = packet()
    user = {'role_output_contract': v5_role_facts.ROLE_OUTPUT_CONTRACT, 'public_evidence': p}
    validator = Draft202012Validator(_format('revise', user)['json_schema']['schema'])
    assert not validator.is_valid({'edit': edit, 'checked_facts': [quote(p)]})
    assert not validator.is_valid({'code_lines': [''], 'prompt': 'Change.', 'checked_facts': [quote(p)]})


def test_reviewer_noop_and_evolver_source_cosmetics_rejected_and_bound_correction_allowed(tmp_path):
    p = packet()
    output = {'checked_facts': [quote(p)], 'edit': {'prompt': 'Inspect  recall.'}}
    adapter, requests = roles(tmp_path, lambda *_: output)
    adapter.role_output_contract = v5_role_facts.ROLE_OUTPUT_CONTRACT
    previous = dict(INITIAL_REVIEWER, prompt='Inspect recall.')
    adapter.set_job(tmp_path/'batch'/'first'/'private')
    with pytest.raises(ContractError, match='no change') as failed:
        adapter.revise_component('reviewer', previous, p)
    output['edit']['prompt'] = 'Check source and delivered entries before assessing recall.'
    adapter.set_job(tmp_path/'batch'/'correction'/'private')
    revised = adapter.revise_component('reviewer', previous, p, prior_error=str(failed.value))
    assert revised == dict(previous, prompt=output['edit']['prompt'])
    corrected = json.loads(requests[-1]['messages'][1]['content'])
    assert corrected['prior_format_error'] == str(failed.value) and corrected['current_strategy'] == previous

    same_ast = {'source': source_edit('def propose(evidence, repairing):\n    return \'\'  # new comment\n')}
    with pytest.raises(ContractError, match='no change'):
        v5_role_facts.revision_payload('evolver', {'edit': same_ast}, current=INITIAL_STRATEGY)
    inert = {'source': source_edit('def propose(evidence, repairing):\n    "a new docstring"\n    pass\n    return ""\n')}
    with pytest.raises(ContractError, match='no change'):
        v5_role_facts.revision_payload('evolver', {'edit': inert}, current=INITIAL_STRATEGY)
    # A genuine prompt edit can retain the original executable bytes.
    both = dict(same_ast, prompt='Seek counterexamples.')
    assert v5_role_facts.revision_payload('evolver', {'edit': both}, current=INITIAL_STRATEGY) == {
        'code': INITIAL_STRATEGY['propose']['code'], 'prompt': both['prompt']}


def test_marked_source_still_runs_the_real_admission_and_legacy_decoding_is_unchanged(tmp_path):
    p = packet()
    output = {'checked_facts': [quote(p)], 'edit': {
        'source': {'first_statement': 'return next([])', 'remaining_lines': []}}}
    adapter, _ = roles(tmp_path, lambda *_: output)
    adapter.v5_enabled = True
    adapter.role_output_contract = v5_role_facts.ROLE_OUTPUT_CONTRACT
    with pytest.raises(ContractError, match='unknown call: next'):
        adapter.revise_component('evolver', INITIAL_STRATEGY, p, decision=choice(p))
    legacy = dict(prompt='Legacy measured policy.', code_lines=policy_code.splitlines(), checked_facts=[quote(p)])
    assert v5_role_facts.revision_payload('evolver', legacy) == {'code': policy_code, 'prompt': legacy['prompt']}
