"""Synthetic candidate admission, metered correction and source-alias regressions."""
from types import SimpleNamespace

import pytest

from phase1_codegen.policy import validate_source
from phase1_codegen.protocol import public_feedback_contract
from rsi_paired.audit import Audit
from rsi_paired.panel import V6_PROTOCOL
from rsi_paired.roles import _format
from rsi_paired.terminal_write import EXPERIENCE_SOURCES, check_terminal_write, unreachable_terminal_write
from rsi_paired.v51_resource_repair import repair_storage_candidates
from rsi_paired.v5_audit import verify_resource_repairs
from rsi_paired.v5_groups import proposal_group
from rsi_paired.v5_roles import checked_plan
from rsi_paired.workflow import ContractError, _Journal, digest


GUARDED = """def remember(state, experience):
    score = experience.get('score', 0)
    if score is None or score <= 0:
        return state
    return {'last': experience.get('history', [])}

def on_event(state, event, context):
    memory = None
    if event.get('type') == 'task_end':
        state = remember(state, event['experience'])
    if event.get('type') == 'task_start':
        memory = [{'id': 'strategy', 'experience': 'Search in steps'}]
    return {'state': state, 'session': event.get('session', {}), 'memory': memory}
"""
WRITER = GUARDED.replace("score is None or score <= 0", "score is not None and score <= 0")


def packet(environment='hotpotqa'):
    return dict(inquiry={'environment.feedback': public_feedback_contract(environment)}, evidence_ids=['pre.diagnosis'])


def hypothesis(provenance):
    return dict(experience_source=provenance, change='Illustrative intervention.', expected_behavior='Observed change.',
                evidence_ids=['pre.diagnosis'])


def test_proof_requires_private_score_a_matching_claim_and_no_other_write_path():
    for environment in ('hotpotqa', 'apps'):
        with pytest.raises(ContractError, match='null test on line 3'):
            check_terminal_write(GUARDED, hypothesis('task_end'), packet(environment))
        check_terminal_write(GUARDED, hypothesis('no_prior_experience'), packet(environment))
    for environment in ('webshop', 'alfworld'):
        check_terminal_write(GUARDED, hypothesis('task_end'), packet(environment))
    for source in (WRITER,
                   GUARDED.replace('        return state', "        state['last'] = 'seen'\n        return state"),
                   GUARDED.replace('    score =', "    alias = state\n    alias['last'] = 1\n    score ="),
                   GUARDED.replace("score is None or score <= 0", "score is None and experience.get('done')"),
                   GUARDED.replace("event['experience']", "{'score': 1}")):
        validate_source(source)
        check_terminal_write(source, hypothesis('task_end'), packet())


def test_other_event_writer_remains_eligible_and_terminal_observation_is_independent():
    source = GUARDED.replace("    memory = None",
        "    memory = None\n    if event.get('type') == 'after_observation':\n        state['last'] = event['action']")
    validate_source(source)
    assert unreachable_terminal_write(source, packet()) == 3
    assert unreachable_terminal_write(WRITER, packet()) is None
    # The terminal event cannot write; the mechanism accumulates public history in an earlier event.
    check_terminal_write(source, hypothesis('other_events'), packet())
    with pytest.raises(ContractError):
        check_terminal_write(source, hypothesis('task_end'), packet())


def test_declared_write_is_bound_for_all_planned_and_alternate_slots_only_in_relevant_environments():
    hyp, alt = hypothesis('task_end'), dict(hypothesis('no_prior_experience'), change='Use a fixed hint.')
    plan = dict(hypotheses=[hyp], retain_reason='', alternative=alt, source=GUARDED)
    assert checked_plan(plan, ['pre.diagnosis'], require_experience_source=True) == plan
    with pytest.raises(ContractError):
        checked_plan(dict(plan, alternative=dict(alt, experience_source='false')),
                     ['pre.diagnosis'], require_experience_source=True)
    for environment, required in [('hotpotqa', True), ('webshop', False)]:
        schema = _format('plan_group', dict(public_evidence=packet(environment)))['json_schema']['schema']
        items = schema['properties']['hypotheses']['items']
        alternate = schema['properties']['alternative']['anyOf'][0]
        assert ('experience_source' in items['required']) == required
        assert items == alternate
        if required:
            assert items['properties']['experience_source']['enum'] == list(EXPERIENCE_SOURCES)


def test_inherited_guard_is_reported_without_relying_on_the_authors_declaration():
    from rsi_paired.terminal_write import parent_terminal_evidence
    from rsi_paired.v6_roles import _proposal_receipts

    facts = packet()
    bank = {'hotpotqa': {'state_wire': '{}'}}
    parent = parent_terminal_evidence(GUARDED, bank, facts['inquiry'])
    assert parent['score_guard_line'] == 3 and parent['source_hash'] == digest(GUARDED)
    assert parent['empty_json_object_by_family'] == {'hotpotqa': True}
    assert parent_terminal_evidence(WRITER, bank, facts['inquiry']) is None
    slot = dict(source=GUARDED, source_hash=digest(GUARDED), valid=True, syntax_repairs=0,
                duplicate=None, error=None, hypothesis=hypothesis('no_prior_experience'))
    receipt = _proposal_receipts({'N1': slot}, facts)['N1']
    assert receipt['valid'] and receipt['terminal_score_guard_line_leaving_state_unchanged'] == 3


class Proposer:
    def __init__(self, repaired):
        self.repaired = repaired
        self.errors = []

    def plan_group(self, policy, parent, facts, seed, **_):
        return dict(hypotheses=[hypothesis('task_end')], source=GUARDED, alternative=None, retain_reason='',
                    loaded_evolver_hash=digest(policy), public_hash=digest(facts))

    def propose_hypothesis(self, policy, parent, facts, seed, previous, error, index, hypothesis, **_):
        self.errors.append(error)
        return dict(source=self.repaired, loaded_evolver_hash=digest(policy), public_hash=digest(facts))

    def check(self, source):
        validate_source(source)


@pytest.mark.parametrize('replacement,repairs,valid', [(WRITER, 1, True), (GUARDED, 5, False)])
def test_proposal_keeps_existing_budget_and_resumes_without_extra_calls(tmp_path, replacement, repairs, valid):
    api = Proposer(replacement)
    batch = SimpleNamespace(api=api, j=_Journal(tmp_path, api, 2), seed=42, original='mother', mother_hash='hash',
                            ledger=[], memory={}, group_summaries={}, group_inputs={}, protocol=V6_PROTOCOL)
    for _ in range(2):
        rows = proposal_group(batch, 'O', {}, packet(), 'meta')
        slot = rows['O1']
        assert slot['valid'] is valid and slot['syntax_repairs'] == len(api.errors) == repairs
        assert all('experience.score is always null' in e for e in api.errors)
        assert slot['drafts'][0]['error'] == api.errors[0]
        assert slot['source'] == (replacement if valid else None)


@pytest.mark.parametrize('flags', [(True, False), (False, True), (True, True), (False, False)])
@pytest.mark.parametrize('second', ['syntax_error', WRITER + '\n# over budget', WRITER])
def test_storage_aliases_share_draws_but_admit_only_matching_declarations(tmp_path, flags, second):
    drafts = iter((GUARDED, second))
    class RepairProposer(Proposer):
        def propose_hypothesis(self, *args):
            self.repaired = next(drafts)
            return super().propose_hypothesis(*args)

        def check(self, source):
            if source == 'syntax_error':
                raise ContractError('synthetic syntax error')
            super().check(source)

    api, facts = RepairProposer(None), packet()
    mother = {'framework': 'mother'}
    batch = SimpleNamespace(api=api, j=_Journal(tmp_path/'batch', api, 2), seed=42, original='mother',
                            mother_hash=digest(mother), branch_storage_repair=True, group_inputs={'O': ({}, facts)})
    def oversized_rows():
        return {'O' + str(i): dict(slot='O' + str(i), source_hash=digest('oversized'), source='oversized',
                    syntax_repairs=3, slot_index=i, valid=False, success_count=None, rejection_stage='preparation',
                    seed=1, hypothesis=hypothesis('task_end' if flag else 'no_prior_experience'), requested_evolver_hash=digest({}),
                    proposal_context_hash=digest(facts)) for i, flag in enumerate(flags, 1)}
    batch.j.seal('H_meta_old', facts)
    for name, row in oversized_rows().items():
        batch.j.seal('slots/' + name, dict(row, valid=True))
    def overflow():
        error = ContractError('Synthetic storage limit')
        error.budget_violation = dict(counter='stored_tokens', used=2, limit=1, step=0,
                                      event='task_end', family='hotpotqa')
        raise error
    original = digest('oversized')
    with pytest.raises(ContractError):
        batch.j.job('preparation/' + original, [batch.mother_hash, original], overflow)
    passed = []
    def qualify(rows):
        sources = {r['source'] for r in rows.values()}
        assert len(sources) == 1
        passed.extend(sources)
        key = digest(next(iter(sources)))
        if next(iter(sources)).endswith('# over budget'):
            with pytest.raises(ContractError) as failure:
                batch.j.job('preparation/' + key, [batch.mother_hash, key], overflow)
            for row in rows.values():
                row.update(valid=False, error=str(failure.value), rejection_stage='preparation', success_count=None)
        else:
            bank = batch.j.job('preparation/' + key, [batch.mother_hash, key], lambda: {})
            batch.j.job('preflight/' + key, [batch.mother_hash, key, digest(bank), 'v5-training-pressure-1'],
                        lambda: {'status': 'passed'})
    for _ in range(2):
        rows = oversized_rows()
        passed.clear()
        repair_storage_candidates(batch, rows, 'meta', qualify)
        receipt = rows['O1']['resource_repair']
        assert receipt == rows['O2']['resource_repair']
        assert len(api.errors) == len(receipt['attempts']) == (2 if any(flags) else 1)
        assert len(passed) == len(set(passed))
        for i, flag in enumerate(flags, 1):
            row = rows['O' + str(i)]
            if any(flags) and second == WRITER:
                assert row['valid'] and row['source'] == WRITER
            elif not flag:
                assert row['valid'] and row['source'] == GUARDED
            else:
                assert not row['valid']
        if any(flags):
            assert receipt['attempts'][0]['status'] == 'terminal_write_contract'
        if len(set(flags)) == 2 and second != WRITER:
            assert receipt['alias_replacement'] == dict(source_hash=digest(GUARDED),
                                                         aliases=['O' + str(flags.index(False) + 1)])
        audit = Audit(tmp_path)
        audit.variable_storage = audit.branch_storage_repair = True
        effective = verify_resource_repairs(audit, 'meta', list(rows), mother, rows, 42)
        assert not audit.errors
        assert effective == {name: row['source'] for name, row in rows.items()}
