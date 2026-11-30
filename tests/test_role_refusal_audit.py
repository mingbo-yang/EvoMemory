"""Replay first and corrected response refusals, including forged requests for an extra draw."""
import json

import pytest

from rsi_paired.audit import Audit
from rsi_paired.coevolution_audit import _self_role_wire, _verify_rejected_role_output
from rsi_paired.coevolution_roles import INITIAL_REVIEWER
from rsi_paired.roles import INITIAL_STRATEGY, SELF_OUTPUT_ROLES
from rsi_paired.v5_role_facts import ROLE_OUTPUT_CONTRACT
from rsi_paired.workflow import ContractError, digest
from tests.test_rsi_coevolution_roles import roles
from tests.test_v54_role_facts import choice, packet, quote


def model_response(value, finish='stop'):
    return {'model': 'synthetic', 'choices': [{'finish_reason': finish,
            'message': {'content': json.dumps(value)}}]}


@pytest.mark.parametrize('role,revision', [
    ('reviewer_decide', False), ('decide', False), ('reviewer_revise', True), ('revise', True)
])
def test_valid_real_path_cannot_be_declared_a_failure_to_get_another_draw(tmp_path, role, revision):
    p = packet()
    reviewer = role.startswith('reviewer_')
    parent = INITIAL_REVIEWER if reviewer else INITIAL_STRATEGY
    model_output = ({'edit': {'prompt': 'Look for a comparison on the same input.'}, 'checked_facts': [quote(p)]}
                    if revision else {k: v for k, v in choice(p).items() if k != 'target_components'})
    adapter, sends = roles(tmp_path, lambda *_: model_output)
    adapter.role_output_contract = ROLE_OUTPUT_CONTRACT
    component = 'reviewer' if reviewer else 'evolver'
    if revision:
        adapter.revise_component(component, parent, p, decision=choice(p))
    else:
        adapter.decide_component(component, parent, p)
    audit = Audit(tmp_path)
    audit.role_replay_tokenizer = adapter.tokens
    outcome = {'ok': False, 'error': 'Claimed failure.', 'draft': None}
    body = json.loads(sends[0]['messages'][1]['content'])
    _verify_rejected_role_output(audit, 'first attempt', role, 'synthetic', body, model_response(model_output), outcome)
    assert any('Valid physical role output was marked failed' in e for e in audit.errors)


@pytest.mark.parametrize('role,fault', [('decide', 'length'), ('reviewer_decide', 'stale_fact'),
                                       ('reviewer_revise', 'unchanged'), ('revise', 'illegal_call'),
                                       ('revise', 'actual_evidence_check')])
def test_refusal_must_reproduce_both_failure_and_draft(tmp_path, role, fault):
    p = packet()
    self_decision = choice(p)
    reviewer = role.startswith('reviewer_')
    parent = dict(INITIAL_REVIEWER, prompt='Same focus.') if reviewer else INITIAL_STRATEGY
    component = 'reviewer' if reviewer else 'evolver'
    value = {k: v for k, v in self_decision.items() if k != 'target_components'}
    if fault == 'stale_fact':
        value['checked_facts'] = [dict(quote(p), value='invented')]
    if fault == 'unchanged':
        value = {'checked_facts': [quote(p)], 'edit': {'prompt': parent['prompt']}}
    if fault in ('illegal_call', 'actual_evidence_check'):
        statement = ('return next([])' if fault == 'illegal_call' else
                     'return {"checked_facts": [], "hypothesis": "Test a different criterion."}')
        value = {'checked_facts': [quote(p)], 'edit': {'source': {'first_statement': statement, 'remaining_lines': []}}}
    raw = model_response(value, finish='length' if fault == 'length' else 'stop')
    adapter, _ = roles(tmp_path, lambda *_: None)
    adapter.role_output_contract = ROLE_OUTPUT_CONTRACT
    sends = []
    def send(request):
        sends.append(request)
        return raw
    adapter.transport = send
    with pytest.raises(ContractError) as failed:
        if role.endswith('decide'):
            adapter.decide_component(component, parent, p)
        else:
            adapter.revise_component(component, parent, p, decision=self_decision)
    physical = json.loads(sends[0]['messages'][1]['content'])
    audit = Audit(tmp_path)
    audit.role_replay_tokenizer = adapter.tokens
    receipt = {'ok': False, 'error': str(failed.value), 'draft': failed.value.draft}
    _verify_rejected_role_output(audit, 'first attempt', role, 'synthetic', physical, raw, receipt)
    assert not audit.errors
    _verify_rejected_role_output(audit, 'correction', role, 'synthetic', physical, raw,
                                 dict(receipt, draft='different untrusted text'))
    assert any('differs from physical replay' in e for e in audit.errors)


def test_forged_failure_with_correct_hashes_cannot_justify_a_second_physical_draw(tmp_path):
    p = packet()
    value = {k: v for k, v in choice(p).items() if k != 'target_components'}
    api, _ = roles(tmp_path, lambda *_: value)
    api.role_output_contract = ROLE_OUTPUT_CONTRACT
    job, role = 'self_decisions/evolver', 'decide'
    base = [digest(INITIAL_STRATEGY), digest(p)]
    first = 'role_outputs/' + job
    correction = 'role_corrections/evolver/self_decisions'
    false_refusal = {'ok': False, 'error': 'Invented failure.', 'draft': None}

    def physical(path, prior_error=None):
        directory = tmp_path / 'batch/jobs' / path
        directory.mkdir(parents=True)
        api.set_job(directory / 'private')
        return api.decide_component('evolver', INITIAL_STRATEGY, p, prior_error=prior_error)

    def seal(path, binding, outcome):
        directory = tmp_path / 'batch/jobs' / path
        (directory/'result.json').write_text(json.dumps({'request_hash': digest(binding),
            'outcome': outcome, 'outcome_hash': digest(outcome)}))

    physical(first)
    seal(first, base, false_refusal)
    retry = {'ok': True, 'value': physical(correction, false_refusal['error'])}
    seal(correction, [job, base, digest(false_refusal), false_refusal['error']], retry)
    (tmp_path/'runtime.json').write_text(json.dumps(dict(context_tokens=api.context, role_limits=api.role_settings,
            self_role_output_budget=dict(policy='remaining_context_after_chat_template', roles=list(SELF_OUTPUT_ROLES)))))
    audit = Audit(tmp_path)
    audit.role_output_contract = ROLE_OUTPUT_CONTRACT
    audit.development_facts = True
    audit.costs_and_wire()
    _self_role_wire(audit, job, role, retry, base, {'current_strategy': INITIAL_STRATEGY, 'public_evidence': p})
    assert audit.errors == ['Valid physical role output was marked failed: ' + first]
