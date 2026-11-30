"""Exercise remaining-context allocation through the physical request and receipt audit."""
import json

import pytest

from rsi_paired.audit import Audit
from rsi_paired.coevolution_audit import _wire
from rsi_paired.roles import SELF_OUTPUT_ROLES
from rsi_paired.v5_role_facts import ROLE_OUTPUT_CONTRACT
from rsi_paired.workflow import ContractError
from tests.test_rsi_coevolution_roles import roles


@pytest.mark.parametrize('role', SELF_OUTPUT_ROLES)
def test_self_role_initial_and_corrected_wires_use_all_unoccupied_tokens(tmp_path, role):
    api, sent = roles(tmp_path, lambda *args: {})
    body = dict(public_evidence=dict(evidence_ids=['pre.diagnosis']))
    api._call(role, 'Instruction.', body, 42)
    assert sent[-1]['max_tokens'] == api.role_settings[role][1]
    body['role_output_contract'] = ROLE_OUTPUT_CONTRACT
    api._call(role, 'Instruction.', body, 42)
    first = sent[-1]['max_tokens']
    body['prior_format_error'] = 'Incorrect source or decision.' * 6
    api._call(role, 'Instruction.', body, 42)
    assert api.role_settings[role][1] < sent[-1]['max_tokens'] < first
    for req in sent[-2:]:
        assert req['max_tokens'] + api.tokens.chat_count(req['messages']) == api.context


def test_truncated_wire_is_charged_once_and_audited_using_server_usage(tmp_path):
    job = 'self_decisions/evolver'
    body = dict(role_output_contract=ROLE_OUTPUT_CONTRACT, public_evidence=dict(evidence_ids=['pre.diagnosis']))
    api, _ = roles(tmp_path, lambda *args: {})
    api.set_job(tmp_path / 'batch/jobs' / job / 'private')
    sent = []

    def transport(req):
        sent.append(req)
        return dict(model=api.model, choices=[dict(finish_reason='length', message=dict(content='{"reason":'))],
                    usage=dict(prompt_tokens=api.tokens.chat_count(req['messages']),
                               completion_tokens=req['max_tokens']))

    api.transport = transport
    for _ in range(2):
        with pytest.raises(ContractError, match='finish_reason=length'):
            api._call('decide', 'Instruction.', body, 42)
    assert len(sent) == 1
    costs = [json.loads(line) for line in (api.root/'role_costs.jsonl').read_text().splitlines()]
    assert len(costs) == 1
    assert costs[0]['completion_tokens'] == costs[0]['max_tokens']
    assert costs[0]['finish_reason'] == 'length'
    runtime = dict(context_tokens=api.context, role_limits=api.role_settings, self_role_output_budget=dict(
        policy='remaining_context_after_chat_template', roles=list(SELF_OUTPUT_ROLES)))
    (tmp_path / 'runtime.json').write_text(json.dumps(runtime))
    audit = Audit(tmp_path)
    audit.costs_and_wire()
    _wire(audit, job, 'decide', {'ok': False})
    assert not audit.errors
    next(iter(audit.intents.values()))[0]['local_prompt_tokens'] += 1
    _wire(audit, job, 'decide', {'ok': False})
    assert any('output allocation' in err for err in audit.errors)


def test_overlong_immutable_input_is_rejected_before_charging(tmp_path):
    api, sent = roles(tmp_path, lambda *args: {}, context=6200)
    body = dict(public_evidence=dict(evidence_ids=['pre.diagnosis']), role_output_contract=ROLE_OUTPUT_CONTRACT)
    with pytest.raises(ValueError, match='revise input requires'):
        api._call('revise', 'Detailed context. ' * 100, body, 42)
    assert not sent
    assert not (api.root / 'role_costs.jsonl').exists()


def test_correction_can_use_remaining_window_below_initial_floor(tmp_path):
    from rsi_paired.roles import _messages
    from rsi_paired.workflow import RoleInputError

    api, sent = roles(tmp_path, lambda *args: {})
    body = dict(public_evidence=dict(evidence_ids=['pre.diagnosis']), role_output_contract=ROLE_OUTPUT_CONTRACT)
    instruction = 'Use the measured counts.'
    api.context = api.tokens.chat_count(_messages(instruction, body)) + api.role_settings['decide'][1]
    api._call('decide', instruction, body, 42)
    corrected = dict(body, prior_format_error='Incorrect citation. Use a displayed ID.')
    api._call('decide', instruction, corrected, 42)
    room = api.context - api.tokens.chat_count(_messages(instruction, corrected))
    assert 0 < room < api.role_settings['decide'][1]
    assert sent[-1]['max_tokens'] == room
    api.context -= room
    with pytest.raises(RoleInputError):
        api._call('decide', instruction, corrected, 42)
    assert len(sent) == 2
