"""Synthetic full rounds cover role-local retry allocation, recovery, and sealed accounting."""
from collections import Counter
import json

import pytest

from rsi_paired.audit import audit_run
from rsi_paired.v5_role_facts import ROLE_OUTPUT_CONTRACT
from rsi_paired.workflow import ContractError
from tests.test_v52_empty_primary import PrimaryFixture, run


class Correctable(PrimaryFixture):
    role_output_contract = ROLE_OUTPUT_CONTRACT

    def __init__(self, faults):
        super().__init__('fresh', revise=True)
        self.faults = faults
        self.calls = Counter()

    def check_output(self, phase, role, prior_error):
        key = (phase, role)
        self.calls[key] += 1
        assert (prior_error is None) == (self.calls[key] == 1)
        if self.calls[key] <= self.faults.get(key, 0):
            raise ContractError('Invalid output: ' + phase, draft='original response')

    def decide_component(self, role, policy, packet, prior_error=None):
        self.check_output('decide', role, prior_error)
        return super().decide_component(role, policy, packet)

    def revise_component(self, role, policy, packet, *, decision=None, prior_error=None):
        self.check_output('revise', role, prior_error)
        return super().revise_component(role, policy, packet, decision=decision)


@pytest.mark.parametrize('faults, expected, repairs', [
    ({('decide', 'reviewer'): 1, ('revise', 'evolver'): 1}, 'paired_complete',
     ['evolver/self_revisions', 'reviewer/self_decisions']),
    ({('decide', 'evolver'): 1, ('revise', 'evolver'): 1}, 'invalid_self_revision',
     ['evolver/self_decisions']),
    ({('decide', 'reviewer'): 2}, 'decision_error', ['reviewer/self_decisions']),
    ({('revise', 'reviewer'): 2}, 'invalid_self_revision', ['reviewer/self_revisions']),
])
def test_shared_role_correction_and_resume(tmp_path, faults, expected, repairs):
    api = Correctable(faults)
    state = run(tmp_path, api)
    assert state['history'][-1]['status'] == expected
    batch = tmp_path / 'batch'
    assert json.loads((batch / 'registration.json').read_text())['role_corrections_per_role_per_round'] == 1
    folders = batch / 'jobs/role_corrections'
    assert sorted(p.parent.relative_to(folders).as_posix() for p in folders.rglob('result.json')) == repairs
    audit = audit_run(tmp_path)
    expected_audit = 'verified_workflow_only' if expected == 'paired_complete' else 'verified_fallback'
    assert audit['status'] == expected_audit, audit['findings']
    (batch / 'commit.json').unlink()
    resumed = Correctable(faults)
    assert run(tmp_path, resumed) == state
    assert not resumed.calls


def test_rebound_or_extra_correction_fails_audit(tmp_path):
    run(tmp_path, Correctable({('revise', 'reviewer'): 1}))
    folder = tmp_path / 'batch/jobs/role_corrections/reviewer'
    correction = folder / 'self_revisions/result.json'
    data = json.loads(correction.read_text())
    data['request_hash'] = 'different evidence or failure'
    correction.write_text(json.dumps(data))
    extra = folder / 'self_decisions/result.json'
    extra.parent.mkdir()
    extra.write_text(correction.read_text())
    audit = audit_run(tmp_path)
    assert audit['status'] == 'audit_failed'
    assert any('multiple corrections' in error for error in audit['findings'])


def test_local_failure_uses_no_correction_or_model_call(tmp_path):
    from rsi_paired.workflow import RoleInputError

    class InvalidInput(PrimaryFixture):
        role_output_contract = ROLE_OUTPUT_CONTRACT

        def decide_component(self, role, policy, packet, prior_error=None):
            if role == 'reviewer':
                assert prior_error is None
                raise RoleInputError('Input exceeds context before a send')
            return super().decide_component(role, policy, packet)

    run(tmp_path, InvalidInput('fresh', revise=True))
    jobs = tmp_path / 'batch/jobs'
    assert not (jobs / 'role_corrections').exists()
    outcome = json.loads((jobs / 'self_decisions/reviewer/result.json').read_text())['outcome']
    assert outcome['error_kind'] == 'role_input'
    assert audit_run(tmp_path)['status'] == 'verified_fallback'


def test_recorded_cutoff_and_repaired_decision_through_request_journal_and_audit(tmp_path):
    from types import SimpleNamespace

    from rsi_paired.audit import Audit
    from rsi_paired.coevolution_audit import _self_role_wire
    from rsi_paired.coevolution_workflow import CoevolutionBatch
    from rsi_paired.roles import INITIAL_STRATEGY, SELF_OUTPUT_ROLES
    from rsi_paired.workflow import _Journal, digest
    from tests.test_rsi_coevolution_roles import roles
    from tests.test_v54_role_facts import packet, quote

    api, _ = roles(tmp_path, lambda *args: {})
    api.role_output_contract = ROLE_OUTPUT_CONTRACT
    evidence = packet()
    valid = dict(should_update=False, reason='Keep the current evidence checks.', expected_effect='Stable.',
                 checked_facts=[quote(evidence)], evidence_ids=['post.review'])
    sends = []

    def transport(req):
        sends.append(req)
        reason, answer = ('length', '{"reason":') if len(sends) == 1 else ('stop', json.dumps(valid))
        return dict(model=api.model, choices=[dict(finish_reason=reason, message=dict(content=answer))],
                    usage=dict(prompt_tokens=api.tokens.chat_count(req['messages']), completion_tokens=40))

    api.transport = transport
    journal = _Journal(tmp_path / 'batch', api, 2)
    batch = SimpleNamespace(api=api, j=journal)
    binding = [digest(INITIAL_STRATEGY), digest(evidence)]
    job = 'self_decisions/evolver'
    result = CoevolutionBatch._role_job(batch, 'self_decisions', 'evolver', binding,
        lambda error: api.decide_component('evolver', INITIAL_STRATEGY, evidence, prior_error=error))
    assert result['target_components'] == []
    assert len(sends) == 2
    body = dict(public_evidence=evidence, current_strategy=INITIAL_STRATEGY)
    runtime = dict(context_tokens=api.context, role_limits=api.role_settings, self_role_output_budget=dict(
        policy='remaining_context_after_chat_template', roles=list(SELF_OUTPUT_ROLES)))
    (tmp_path / 'runtime.json').write_text(json.dumps(runtime))
    audit = Audit(tmp_path)
    audit.role_output_contract = ROLE_OUTPUT_CONTRACT
    audit.development_facts = True
    audit.costs_and_wire()
    receipt = audit.outcome(job)
    corrected_body, corrected_answer, _ = _self_role_wire(audit, job, 'decide', receipt, binding, body)
    assert corrected_body['prior_format_error'] == 'Role output incomplete; finish_reason=length'
    assert corrected_answer == valid
    assert len(audit.intents) == 2
    assert not audit.errors
