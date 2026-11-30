"""Synthetic model wires and durable two-role reflections for v5."""
import json
from copy import deepcopy

import pytest

from phase1_codegen.program import BASELINE_SOURCE
from rsi_paired.coevolution_roles import INITIAL_REVIEWER
from rsi_paired.roles import INITIAL_STRATEGY
from rsi_paired import v5_roles
from rsi_paired.workflow import ContractError, InfrastructurePending, _Journal, digest
from tests.test_rsi_coevolution_roles import roles


def hypothesis(change='Improve object matching'):
    return dict(evidence_ids=['pre.diagnosis'], change=change, expected_behavior='Fewer irrelevant retrievals.')


def group(parent=(), siblings=(), count=1, unique=1, replacement=False):
    view = dict(submitted=count, parent_copies=list(parent), sibling_copies=dict(siblings),
                unique_new=unique, invalid=[])
    return dict(initial=view, final=deepcopy(view), hypotheses=[hypothesis() for _ in range(count)],
                retry={'still_duplicate': True} if replacement else None)


def facts():
    return dict(phase='primary', round=1, reasons=['P:all_copy_parent'],
                required_group_citation='primary.proposal_groups',
                evidence_ids=['primary.proposal_groups', 'pre.diagnosis'],
                observations={'primary.proposal_groups': {'P': group(parent=['P1'], unique=0)},
                              'pre.diagnosis': {'findings': []}})


def response():
    return dict(evidence_ids=['primary.proposal_groups', 'pre.diagnosis'],
                reason='A copied program left the intervention untested.', strategy_action='revise',
                next_strategy='State one measurable memory change supported by a learning witness.')


def test_combined_group_generates_first_source_with_shared_evidence(tmp_path):
    first = dict(hypotheses=[hypothesis()], retain_reason='', source=BASELINE_SOURCE, alternative=None)
    def handler(role, req):
        if role == 'rsi_plan_group':
            schema = req['response_format']['json_schema']['schema']
            assert schema['properties']['hypotheses']['maxItems'] == 3
            return first
        assert role == 'rsi_propose'
        return {'source': BASELINE_SOURCE}
    adapter, requests = roles(tmp_path, handler)
    packet = {'evidence_ids': ['pre.diagnosis'], 'diagnosis': {'findings': []}}
    expected = adapter.plan_group(INITIAL_STRATEGY, BASELINE_SOURCE, packet, 42)
    assert len(requests) == 1 and expected['source'] == BASELINE_SOURCE
    assert expected['public_hash'] == digest(packet) and expected['loaded_evolver_hash'] == digest(INITIAL_STRATEGY)
    adapter.propose_hypothesis(INITIAL_STRATEGY, BASELINE_SOURCE, packet, 43, None, None, 1, hypothesis())
    body = json.loads(requests[1]['messages'][1]['content'])
    assert body['public_evidence'] == packet and body['assigned_hypothesis'] == hypothesis()


def test_true_abstention_and_distinct_hypotheses():
    plan = dict(hypotheses=[], retain_reason='Only inconclusive evidence.', source=None, alternative=None)
    assert v5_roles.checked_plan(plan, []) == plan
    with pytest.raises(ContractError):
        v5_roles.checked_plan(dict(plan, retain_reason=''), [])
    h = hypothesis()
    for bad in (dict(plan, hypotheses=[h], source=None), dict(plan, hypotheses=[h] * 2, source='S'),
                dict(plan, source='S'), dict(plan, hypotheses=[dict(h, evidence_ids=['hidden'])], source='S')):
        with pytest.raises(ContractError):
            v5_roles.checked_plan(bad, ['pre.diagnosis'])


def test_reflection_triggers_initial_and_after_replacement():
    copied = group(count=3, parent=['P1', 'P2', 'P3'], unique=0)
    copied['final'] = group(count=3, parent=['P2', 'P3'])['final']
    assert 'P:all_copy_parent' in v5_roles.duplicate_reasons({'P': copied}, {})
    sibling = group(count=3, siblings=[('P2', 'P1'), ('P3', 'P1')])
    assert 'P:three_identical' in v5_roles.duplicate_reasons({'P': sibling}, {})
    assert 'N:replacement_duplicate' in v5_roles.duplicate_reasons({'N': group(replacement=True)}, {})
    assert v5_roles.duplicate_reasons({'P': group()}, {'P': group()}) == []
    assert v5_roles.duplicate_reasons({'P': group(count=0, unique=0)}, {'P': copied}) == []
    collision = group(count=2, siblings=[('P2', 'P1')])
    assert v5_roles.duplicate_reasons({'P': collision}, {'P': copied}) == ['consecutive_duplicate_rounds']


def test_missing_second_role_recovers_with_first_wire_reused(tmp_path):
    fail = True
    def handler(role, request):
        if role == 'rsi_evolver_reflect' and fail:
            raise ConnectionError('Synthetic unavailable model')
        return response()
    adapter, requests = roles(tmp_path, handler)
    adapter.v5_enabled = True
    journal = _Journal(tmp_path / 'batch', adapter, 2)
    policies = {'reviewer': INITIAL_REVIEWER, 'evolver': INITIAL_STRATEGY}
    def run():
        return v5_roles.collect_reflections(journal, 'primary', tuple(policies), policies, facts(), ['P:all_copy_parent'])
    with pytest.raises(InfrastructurePending):
        run()
    assert (journal.root/'jobs/duplicate_reflections/primary/reviewer/0/result.json').is_file()
    assert not (journal.root/'duplicate_reflections/primary.json').exists()
    fail = False
    receipt = run()
    assert run() == receipt
    names = [r['response_format']['json_schema']['name'] for r in requests]
    assert names == ['rsi_reviewer_reflect', 'rsi_evolver_reflect', 'rsi_evolver_reflect']
    for role in policies:
        assert receipt['roles'][role]['response'] == response()
        assert v5_roles.decision_packet({'evidence_ids': []}, receipt, role)['own_duplicate_reflection'] == response()


def test_malformed_mandatory_reflection_does_not_release_round(tmp_path):
    def handler(role, request):
        if 'prior_format_error' not in json.loads(request['messages'][1]['content']):
            return dict(response(), evidence_ids=['primary.proposal_groups'])
        return response()
    adapter, requests = roles(tmp_path, handler)
    journal = _Journal(tmp_path/'batch', adapter, 2)
    receipt = v5_roles.collect_reflections(journal, 'meta', ('reviewer',), {'reviewer': INITIAL_REVIEWER},
                                           facts(), ['N:all_copy_parent'])
    assert len(requests) == 2 and receipt['roles']['reviewer']['job'].endswith('reviewer/1')


def test_v5_evolver_binds_own_affirmative_choice(tmp_path):
    def handler(role, request):
        return {'code': INITIAL_STRATEGY['propose']['code'], 'prompt': 'Use attributable retrieval defects.'}
    adapter, requests = roles(tmp_path, handler)
    adapter.v5_enabled = True
    packet = {'evidence_ids': ['post.review']}
    choice = dict(should_update=True, target_components=['propose'], evidence_ids=['post.review'],
                  reason='The proposals copied the deployed program.', expected_effect='One distinct behavior.')
    adapter.revise_component('evolver', INITIAL_STRATEGY, packet, decision=choice)
    body = json.loads(requests[0]['messages'][1]['content'])
    assert body['self_decision'] == choice and body['public_evidence'] == packet
    for invalid in (None, dict(choice, evidence_ids=['unregistered']), dict(choice, should_update=False)):
        with pytest.raises(ContractError):
            adapter.revise_component('evolver', INITIAL_STRATEGY, packet, decision=invalid)
    assert len(requests) == 1


def test_storage_protocol_delivers_permissions_on_the_proposal_wire(tmp_path):
    from rsi_paired.panel import V5_FORMAL, V51_FORMAL

    submitted = dict(hypotheses=[hypothesis()], retain_reason='', source=BASELINE_SOURCE, alternative=None)
    def handler(role, request):
        return submitted if role == 'rsi_plan_group' else {'source': BASELINE_SOURCE}

    adapter, requests = roles(tmp_path, handler)
    packet = {'evidence_ids': ['pre.diagnosis']}
    for i, protocol in enumerate([V5_FORMAL, V51_FORMAL]):
        adapter.protocol = protocol
        adapter.plan_group(INITIAL_STRATEGY, BASELINE_SOURCE, packet, i)
        adapter.propose_hypothesis(INITIAL_STRATEGY, BASELINE_SOURCE, packet, i, None, None, 0, hypothesis())
        for call in requests[-2:]:
            system, user = call['messages']
            fields = json.loads(user['content'])['event_contract']['inputs']['event']['always']
            assert ('storage_budget' in fields) == (protocol == V51_FORMAL)
            assert ('# memory_capacity_tokens:' in system['content']) == (protocol == V51_FORMAL)
            if protocol == V51_FORMAL:
                assert '16384 stored tokens' not in system['content']
