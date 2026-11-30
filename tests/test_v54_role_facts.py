"""Development fact, bounded response and admission contracts on synthetic native rows."""
import json
import pytest

from rsi_paired import v5_role_facts as facts
from rsi_paired.coevolution_roles import INITIAL_REVIEWER
from rsi_paired.roles import INITIAL_STRATEGY, _format, policy_instruction
from rsi_paired.workflow import ContractError
from tests.test_rsi_coevolution_roles import roles


def packet():
    rows = [dict(family='heat', task_id='synthetic', episode_hash='a' * 64, score=0, status='completed')]
    return dict(evidence_ids=['post.review'], development_evidence=facts.build_facts(
        'post_primary', 'one mother', {'learning': {'heat': dict(successes=7, tasks=10)}}, rows))


def quote(p):
    return next(iter(facts.quotes(p['development_evidence']).values()))


def choice(p):
    return dict(should_update=True, target_components=['propose'], evidence_ids=['post.review'],
                reason='Investigate the failure.', expected_effect='Test a new retrieval choice.', checked_facts=[quote(p)])


policy_code = """def propose(evidence, repairing):
    facts = evidence['development_evidence']
    items = []
    for panel in facts['family_scores'].values():
        for family, row in panel.items():
            items.append({'id': row['id'], 'family': family, 'value': str(row['successes']) + '/' + str(row['tasks'])})
            break
        if items:
            break
    return {'checked_facts': items, 'hypothesis': 'Test a different explanation.'}
"""


def test_measured_records_preserve_zero_and_reject_missing_and_stale():
    p = packet()
    table = p['development_evidence']
    row = table['records'][0]
    facts.check_facts([dict(id=row['id'], family='heat', value='failure')], table)
    for changed in [dict(quote(p), family='cool'), dict(quote(p), value='0/10'),
                    dict(quote(p), id='last-round'), {}, None]:
        with pytest.raises(ContractError):
            facts.check_facts([changed], table)
    fresh = facts.build_facts('primary', 'new mother', {}, [])
    assert fresh['records'] == [] and fresh['family_scores'] == {}
    facts.check_facts([], fresh)
    with pytest.raises(KeyError):
        facts.build_facts('primary', 'source', {'learning': {'heat': dict(tasks=10)}}, [])


def test_revised_evolver_real_path_and_missing_optional_field(tmp_path):
    p = packet()
    output = dict(prompt='Seek a testable opportunity.', code_lines=policy_code.splitlines(), checked_facts=[quote(p)])
    adapter, requests = roles(tmp_path, lambda *_: output)
    adapter.set_job(tmp_path/'batch'/'admission-1'/'private')
    adapter.v5_enabled = True
    revised = adapter.revise_component('evolver', INITIAL_STRATEGY, p, decision=choice(p))
    assert revised['propose'] == {'code': policy_code, 'prompt': output['prompt']}
    body = json.loads(requests[0]['messages'][1]['content'])
    assert body['public_evidence']['development_evidence'] == p['development_evidence']
    instructions = policy_instruction(revised, dict(p, role_phase='propose', proposal_slot={'index': 1}), False)
    assert '7/10' in instructions and 'Untested guidance' in instructions
    output['code_lines'] = policy_code.replace("    items = []", "    unused = evidence.get('mixed', {})\n    items = []").splitlines()
    adapter.set_job(tmp_path/'batch'/'admission-2'/'private')
    with pytest.raises(ContractError, match='mixed'):
        adapter.revise_component('evolver', INITIAL_STRATEGY, p, decision=choice(p))
    output['code_lines'] = policy_code.replace('    items = []', '    items = next([])').splitlines()
    adapter.set_job(tmp_path/'batch'/'admission-3'/'private')
    with pytest.raises(ContractError, match='unknown call: next'):
        adapter.revise_component('evolver', INITIAL_STRATEGY, p, decision=choice(p))
    assert len(requests) == 3


def test_reviewer_facts_bounded_and_separate_from_explanation(tmp_path):
    p = packet()
    output = dict(prompt='Inspect alternate explanations.', checked_facts=[quote(p)])
    adapter, _ = roles(tmp_path, lambda *_: output)
    assert adapter.revise_component('reviewer', INITIAL_REVIEWER, p)['prompt'] == output['prompt']
    output['checked_facts'][0]['value'] = '9/10'
    adapter.set_job(tmp_path/'batch'/'admission-2'/'private')
    with pytest.raises(ContractError, match='Incorrect or stale'):
        adapter.revise_component('reviewer', INITIAL_REVIEWER, p)
    user = dict(evidence=dict(parent={}, development_evidence=p['development_evidence']))
    schema = _format('diagnose', user)['json_schema']['schema']
    finding = dict(evidence_ids=['parent'], judgment='insufficient_evidence', interpretation='Could be incidental.', fact_ids=[])
    reply = dict(checked_facts=[quote(p)], findings=[finding])
    facts.validate_response('diagnose', user, reply, schema)
    for invalid in [dict(finding, interpretation='x'*221), dict(finding, evidence_ids=['parent']*4)]:
        with pytest.raises(ContractError):
            facts.validate_response('diagnose', user, dict(reply, findings=[invalid]), schema)


def test_wrong_family_episode_cannot_support_a_diagnosis():
    row = dict(family='heat', task_id='h', episode_hash='e', score=0, status='completed')
    table = facts.build_facts('diagnose', 'mother', {'learning': {'cool': dict(successes=7, tasks=10)}}, [row])
    source = dict(development_evidence=table, **{'inquiry.heat.failure': row})
    claimed = dict(evidence_ids=['inquiry.heat.failure'], fact_ids=[table['family_scores']['learning']['cool']['id']])
    with pytest.raises(ContractError, match='matching'):
        facts.check_finding(claimed, source)
    facts.check_finding(dict(claimed, fact_ids=[table['records'][0]['id']]), source)


def test_reusable_policy_cannot_persist_a_stage_bound_id():
    proof = quote(packet())
    with pytest.raises(ContractError, match='stage-specific'):
        facts.revision_payload('reviewer', dict(prompt='Keep citing ' + proof['id'], checked_facts=[proof]))
