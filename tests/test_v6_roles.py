"""Synthetic v6 role conversations, qualification, cross-round binding, and bounded evidence."""
import json
from copy import deepcopy
from threading import Barrier

import pytest

from phase1_codegen.program import BASELINE_SOURCE, Program
from rsi_paired.coevolution_roles import INITIAL_REVIEWER
from rsi_paired.panel import V6_PROTOCOL
from rsi_paired.roles import INITIAL_STRATEGY
from rsi_paired.v5_role_facts import quotes
from rsi_paired.v5_self_role import ROLE_OUTPUT_CONTRACT
from rsi_paired.v6_roles import V6Roles, _diagnostic_samples, _feedback_view, _score_panel
from rsi_paired.workflow import _Journal, _read, digest
from tests.test_rsi_coevolution_roles import roles


class SyntheticNative:
    def __init__(self):
        self.prepared = []
        self.probed = []

    def verified_learning_evidence(self, ledger):
        return ledger

    def prepare(self, source, mother_source, mother_memory, ledger, *, job):
        self.prepared.append(source)
        return {'cool': {'snapshot_hash': digest(source)}}

    def preflight(self, source, prepared, ledger, *, job):
        self.probed.append(source)
        if source.endswith('# synthetic overflow'):
            violation = dict(family='cool', event='task_end', step=3, counter='stored_tokens', used=19, limit=18)
            return dict(status='rejected', first_violation=violation)
        return dict(status='passed')


def fixture(tmp_path, handler):
    api, calls = roles(tmp_path, handler)
    api.protocol = V6_PROTOCOL
    api.development_facts = api.v5_enabled = True
    api.role_output_contract = ROLE_OUTPUT_CONTRACT
    api.inquiry_round_size = 6
    native = SyntheticNative()
    return V6Roles(api, native), _Journal(tmp_path / 'batch', api, 2), native, calls


def row(index, family='cool', score=1):
    return dict(task_id=f'synthetic/{index}', episode_hash=digest(index), phase='learning',
                score=score, native_score=score, status='completed', family=family)


def measured(body):
    packet = body.get('public_evidence', body['evidence'] if 'evidence' in body else {})
    return list(quotes(packet['development_evidence']).values())[:1]


def diagnose(body):
    return dict(checked_facts=measured(body), findings=[dict(evidence_ids=['parent.source'], fact_ids=[],
                interpretation='The synthetic observed source could warrant a small test.', judgment='insufficient_evidence')])


def plan(source):
    hypotheses = [dict(change='Investigate a synthetic intervention.', expected_behavior='A distinct delivery.',
                       evidence_ids=['pre.diagnosis'])] if source else []
    return dict(hypotheses=hypotheses, source=source, alternative=None,
                retain_reason='' if hypotheses else 'The synthetic receipt is inconclusive.')


def feedback(retained='old'):
    return dict(screen={}, confirm={'m': [row(2)]}, mechanisms={'m': dict(labels=['parent'], source_hash='s', pre_memory_hash='p')},
                shortlist={'parent': 'm'}, decision={'selected': 'm'}, retained_branch=retained)


def test_paired_common_diagnosis_seeds_qualification_and_branch_scoped_repair(tmp_path):
    base = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    new = dict(reviewer=dict(INITIAL_REVIEWER, prompt='Distinguish actions from feedback.'), evolver=INITIAL_STRATEGY)
    overflow, fixed = BASELINE_SOURCE + '\n# synthetic overflow', BASELINE_SOURCE + '\n# synthetic repaired'
    def handle(role, request):
        body = json.loads(request['messages'][-1]['content'])
        if role == 'rsi_diagnose':
            return diagnose(body)
        if role == 'rsi_plan_group':
            return plan(overflow)
        assert role == 'rsi_propose' and body['own_draft'] == overflow
        return {'source': fixed}
    adapter, journal, native, calls = fixture(tmp_path, handle)
    ledger = [dict(row(0), program_hash=Program(BASELINE_SOURCE).hash)]
    kwargs = dict(roles_by_branch={'old': base, 'pending': new}, mother_source=BASELINE_SOURCE, mother_memory={},
                  evidence=dict(history=[], feedback=None), seed=123, ledger=ledger)
    out = adapter.generate_groups(journal, **kwargs)
    assert [r['source'] for branch in out.values() for r in branch.values()] == [fixed, fixed]
    assert native.prepared == native.probed == [overflow, fixed]
    assert out['old']['O1']['resource_repair']['owner'] == 'O1'
    assert out['pending']['N1']['resource_repair']['owner'] == 'N1'
    for role in ('rsi_diagnose', 'rsi_plan_group', 'rsi_propose'):
        left, right = [call for call in calls if call['response_format']['json_schema']['name'] == role]
        assert left['seed'] == right['seed']
        if role == 'rsi_diagnose':
            assert left['messages'][-1] == right['messages'][-1]
        else:
            bodies = [json.loads(call['messages'][-1]['content']) for call in (left, right)]
            assert all(b['current_source'] == BASELINE_SOURCE for b in bodies)
    count = len(calls)
    assert adapter.generate_groups(journal, **kwargs) == out and len(calls) == count


@pytest.mark.parametrize(('arm', 'allowed'), [('A', []), ('B', ['reviewer']), ('C', ['evolver']), ('D', ['reviewer', 'evolver'])])
def test_survivor_authors_next_pending_from_shared_sealed_feedback(tmp_path, arm, allowed):
    base = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    pending = deepcopy(base)
    pending['evolver']['propose']['prompt'] = 'Investigate previously untested memory changes.'
    def handle(role, request):
        body = json.loads(request['messages'][-1]['content'])
        if role == 'rsi_diagnose':
            return diagnose(body)
        if role == 'rsi_plan_group':
            return plan(None)
        if role.endswith('decide'):
            out = dict(checked_facts=measured(body), should_update=True, reason='Synthetic comparison.',
                       evidence_ids=['confirm'], expected_effect='Change prospective tests.')
            if role == 'rsi_reviewer_decide':
                out['assessments'] = [dict(claim_id='c1', observation_verdict='unsettled',
                    warranted_judgment='insufficient_evidence', warranted_rationale='Limited recorded evidence.',
                    judgment='unresolved', rationale='No intervention in the synthetic panel.', evidence_ids=['confirm'])]
            return out
        return dict(checked_facts=measured(body), edit={'prompt': 'Compare observed and predicted memory delivery.'})
    adapter, journal, _, calls = fixture(tmp_path, handle)
    adapter.generate_groups(journal, roles_by_branch={'old': base, 'pending': pending}, mother_source=BASELINE_SOURCE,
                            mother_memory={}, evidence=dict(history=[], feedback=None), seed=22, ledger=[])
    result = adapter.revise_roles(journal, arm=arm, retained_roles=pending, feedback=feedback('pending'), seed=22)
    assert sorted(result['decisions']) == sorted(allowed)
    if allowed:
        assert set(result['revisions']) == set(allowed) and result['pending']
        for role in ('evolver', 'reviewer'):
            assert (result['pending'][role] != pending[role]) == (role in allowed)
    else:
        assert result['pending'] is None
    for call in calls:
        role = call['response_format']['json_schema']['name']
        if role in ('rsi_decide', 'rsi_revise'):
            body = json.loads(call['messages'][-1]['content'])
            assert body['current_strategy'] == pending['evolver']
            assert body['public_evidence']['retained_branch'] == 'pending'
    with pytest.raises(ValueError, match='surviving'):
        adapter.revise_roles(journal, arm=arm, retained_roles=base, feedback=feedback('pending'), seed=22)


def test_duplicate_reflection_uses_survivor_and_reaches_its_decision(tmp_path):
    def handle(role, request):
        body = json.loads(request['messages'][-1]['content'])
        if role == 'rsi_diagnose':
            return diagnose(body)
        if role == 'rsi_plan_group':
            return plan(BASELINE_SOURCE)
        if role == 'rsi_evolver_reflect':
            return dict(strategy_action='retain', reason='The only submission matched the parent.',
                        next_strategy='Design a distinct change.', evidence_ids=['proposal_groups', 'confirm'])
        assert role == 'rsi_decide'
        assert body['public_evidence']['own_duplicate_reflection']['strategy_action'] == 'retain'
        return dict(checked_facts=measured(body), should_update=False, reason='Synthetic control.',
                    evidence_ids=['confirm'], expected_effect='Keep the strategy.')
    adapter, journal, _, calls = fixture(tmp_path, handle)
    bundle = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    adapter.generate_groups(journal, roles_by_branch={'old': bundle}, mother_source=BASELINE_SOURCE,
                            mother_memory={}, evidence=dict(history=[], feedback=None), seed=13, ledger=[])
    output = adapter.revise_roles(journal, arm='C', retained_roles=bundle, feedback=feedback(), seed=13)
    assert output['pending'] is None and output['duplicate_reflections']['reasons'] == ['old:all_copy_parent']
    count = len(calls)
    adapter.reflect_only(journal, arm='C', retained_roles=bundle, feedback=feedback(), seed=13)
    assert len(calls) == count


def test_round_ten_evidence_bounds_and_native_null_rewards():
    families = ('clean', 'cool', 'heat', 'light', 'simple', 'two')
    rows = [dict(row(i, families[i % 6], (i // 6) % 2), program_hash='s') for i in range(870)]
    for r in rows:
        r['evidence'] = dict(review_witness=dict(transitions=[dict(step=3, action='test action',
            feedback='synthetic recorded feedback', delivery=dict(request_hash=digest(r['task_id']),
            packed_entries=1, excerpt=dict(text='w' * 300)))]))
    rows[0].update(score=None, native_score=None, status='deployed_learning_hook_failure')
    samples = _diagnostic_samples(rows, 's')
    assert len(samples) == 12 and all(r['score'] in (0, 1) for r in samples)
    public = _score_panel({'published': rows})
    assert sum(r['tasks'] for r in public['family_scores']['published'].values()) == 869
    assert public['statuses']['published']['clean']['deployed_learning_hook_failure'] == 1
    record = feedback()
    keys = [digest(i) for i in range(7)]
    record.update(mechanisms={k: dict(labels=['parent' if i == 0 else str(i)], source_hash=k, pre_memory_hash=k)
                              for i, k in enumerate(keys)}, screen={k: rows[6:66] for k in keys},
                  confirm={k: rows[66:156] for k in keys[:3]}, shortlist={'parent': keys[0]})
    view = _feedback_view(record)
    assert view['screen']['task_count'] == 60 and view['confirm']['task_count'] == 90
    assert len(json.dumps(view)) < 26000 and len(json.dumps(public)) < 2400
    assert len(view['screen']['observations']) == 7 and len(view['confirm']['observations']) == 3
    assert len({sample['task_id'] for phase in ('screen', 'confirm')
                for sample in view[phase]['observations'].values()}) == 2
    assert 'synthetic/50"' not in json.dumps(view)


@pytest.mark.parametrize('corrected', [True, False])
def test_invalid_diagnosis_gets_one_grounded_correction_or_an_unscored_group(tmp_path, corrected):
    def handle(role, request):
        body = json.loads(request['messages'][-1]['content'])
        if role == 'rsi_plan_group':
            return plan(None)
        assert role == 'rsi_diagnose'
        result = diagnose(body)
        if not corrected or 'format_correction' not in body:
            result['findings'][0]['evidence_ids'] = ['nonexistent.evidence']
        return result
    adapter, journal, _, calls = fixture(tmp_path, handle)
    old = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    result = adapter.generate_groups(journal, roles_by_branch={'old': old}, mother_source=BASELINE_SOURCE,
                                     mother_memory={}, evidence=dict(history=[], feedback=None), seed=42, ledger=[])
    assert result == {'old': {}}
    first, second = [json.loads(c['messages'][-1]['content']) for c in calls
                     if c['response_format']['json_schema']['name'] == 'rsi_diagnose']
    receipt = second.pop('format_correction')
    assert first == second and receipt['previous_response']['response_hash']
    sealed = _read(journal.root / 'v6_proposals.json')['branches']['old']
    assert sealed['group']['status'] == ('retained' if corrected else 'invalid_diagnosis')
    if not corrected:
        assert not sealed['claims'] and len(sealed['diagnosis']['errors']) == 2


def test_v6_episode_facts_display_exact_match_and_correction_names_the_failed_finding(tmp_path):
    from rsi_paired.v5_role_facts import cited_fact_ids
    case = {key: value for key, value in row(1, score=0).items() if key in ('task_id', 'family', 'episode_hash', 'score')}
    cited = 'inquiry.cool.failure'
    # This case and the current-source sample are different episodes of the same family and score.
    public = {'parent.source': BASELINE_SOURCE, cited: case, 'learning.2': row(2, score=0)}
    def handle(role, request):
        body = json.loads(request['messages'][-1]['content'])
        evidence = body['evidence']
        facts = evidence['development_evidence']
        scope = facts['scope'][:16]
        correct, = evidence[cited]['record_fact_ids']
        assert correct != scope + '-r0' and correct == next(r['id'] for r in facts['records'] if r['episode_hash'] == case['episode_hash'])
        assert [correct] == cited_fact_ids(cited, evidence, facts)
        wrong = facts['family_scores']['learning']['cool']['id']
        correction = body.get('format_correction')
        if correction:
            assert correction['previous_response']['citation_mismatch'] == dict(finding_number=2,
                provided_fact_ids=[wrong], verified_fact_ids_by_evidence={cited: [correct]})
        def finding(refs, ids):
            return dict(evidence_ids=refs, fact_ids=ids, interpretation='Synthetic observed outcome.',
                        judgment='insufficient_evidence')
        return dict(checked_facts=measured(body), findings=[finding(['parent.source'], []),
                    finding([cited], [correct if correction else wrong])])
    adapter, journal, _, calls = fixture(tmp_path, handle)
    result = adapter._diagnosis(journal, 'O', {'mother_hash': 'synthetic'}, INITIAL_REVIEWER, public)
    assert 'status' not in result and len(calls) == 2
    bodies = [json.loads(w['messages'][-1]['content']) for w in calls]
    assert bodies[0]['evidence'] == bodies[1]['evidence']


def test_v6_independent_proposals_overlap_and_keep_distinct_job_bindings(tmp_path):
    concurrent_slots = Barrier(2)

    def handle(role, request):
        body = json.loads(request['messages'][-1]['content'])
        if role == 'rsi_diagnose':
            return diagnose(body)
        if role == 'rsi_plan_group':
            response = plan(BASELINE_SOURCE + '\n# candidate one')
            first = response['hypotheses'][0]
            response['hypotheses'].extend(dict(first, change=f'Investigate synthetic change {i}.')
                                          for i in (2, 3))
            return response
        assert role == 'rsi_propose'
        concurrent_slots.wait(timeout=8)
        return {'source': BASELINE_SOURCE + f'\n# candidate {body["proposal_slot"]["index"]}'}

    adapter, journal, _, calls = fixture(tmp_path, handle)
    adapter.api.candidate_workers = 3
    bundle = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    args = dict(roles_by_branch={'old': bundle}, mother_source=BASELINE_SOURCE, mother_memory={},
                evidence=dict(history=[], feedback=None), seed=13, ledger=[])
    results = adapter.generate_groups(journal, **args)
    assert list(results['old']) == ['O1', 'O2', 'O3']
    intents = [_read(path) for path in (tmp_path / 'roles/requests').glob('*/intent.json')]
    proposals = {intent['job']: intent for intent in intents if intent['role'] == 'propose'}
    assert set(proposals) == {f'batch/jobs/proposals/O{i}/initial/0/private' for i in (2, 3)}
    assert len({intent['request']['seed'] for intent in proposals.values()}) == 2
    count = len(calls)
    assert adapter.generate_groups(journal, **args) == results
    assert len(calls) == count


def test_paired_plans_and_role_decisions_each_fill_two_workers(tmp_path):
    plans, decisions = Barrier(2), Barrier(2)

    def handle(role, request):
        body = json.loads(request['messages'][-1]['content'])
        if role == 'rsi_diagnose':
            return diagnose(body)
        if role == 'rsi_plan_group':
            plans.wait(timeout=8)
            return plan(None)
        assert role in ('rsi_reviewer_decide', 'rsi_decide')
        decisions.wait(timeout=8)
        output = dict(checked_facts=measured(body), should_update=False, reason='Evidence supports retaining the policy.',
                      evidence_ids=['confirm'], expected_effect='Keep the current policy.')
        if role == 'rsi_reviewer_decide':
            output['assessments'] = [dict(claim_id='c1', observation_verdict='unsettled',
                warranted_judgment='insufficient_evidence', warranted_rationale='Limited recorded evidence.',
                judgment='unresolved', rationale='No intervention in the synthetic panel.', evidence_ids=['confirm'])]
        return output

    adapter, journal, _, _ = fixture(tmp_path, handle)
    adapter.api.candidate_workers = 4
    bundle = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    results = adapter.generate_groups(journal, roles_by_branch={'old': bundle, 'pending': bundle},
                                      mother_source=BASELINE_SOURCE, mother_memory={},
                                      evidence=dict(history=[], feedback=None), seed=13, ledger=[])
    assert results == {'old': {}, 'pending': {}}
    revision = adapter.revise_roles(journal, arm='D', retained_roles=bundle, feedback=feedback(), seed=13)
    assert list(revision['decisions']) == ['reviewer', 'evolver']
    assert all(not row['should_update'] for row in revision['decisions'].values())
    assert revision['pending'] is None


@pytest.mark.parametrize('families', [('hotpotqa',), ('webshop',), ('call_based', 'stdio')])
def test_interactive_registered_families_reach_diagnosis_and_round_feedback(tmp_path, families):
    def handle(role, request):
        body = json.loads(request['messages'][-1]['content'])
        if role == 'rsi_diagnose':
            scores = body['evidence']['mixed.family_outcomes']['learning']
            assert set(scores) == set(families)
            return diagnose(body)
        assert role == 'rsi_plan_group'
        return plan(None)

    adapter, journal, _, _ = fixture(tmp_path, handle)
    adapter.api.registered_families = families
    adapter = V6Roles(adapter.api, adapter.native)
    bundle = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    history = [dict(row(i, family=family, score=i % 2), program_hash=Program(BASELINE_SOURCE).hash)
               for i, family in enumerate(families)]
    previous = feedback()
    previous['confirm']['m'] = history
    result = adapter.generate_groups(journal, roles_by_branch={'old': bundle}, mother_source=BASELINE_SOURCE,
                                     mother_memory={}, evidence=dict(history=[], feedback=previous),
                                     seed=13, ledger=history)
    assert result == {'old': {}}
    packet = _read(journal.root / 'proposal_packets/O.json')
    scores = packet['inquiry']['previous.round_feedback']['confirm']['family_scores']['parent']
    assert scores == {family: dict(tasks=1, successes=i % 2) for i, family in enumerate(families)}


@pytest.mark.parametrize(('environment', 'availability', 'score'), [
    ('hotpotqa', 'always_null', None), ('apps', 'always_null', None),
    ('webshop', 'optional', 0.5), ('alfworld', 'public', 1),
])
def test_environment_feedback_contract_matches_terminal_replay(environment, availability, score):
    from phase1_codegen.hooks import public_terminal_experience
    from phase1_codegen.policy import Rejected
    from phase1_codegen.protocol import public_feedback_contract

    contract = public_feedback_contract(environment)
    assert contract['availability'] == availability
    episode = dict(environment=environment, executor=f'baseline.environments.{environment}.Game',
                   public_feedback=score, score=1)
    assert public_terminal_experience(episode)['score'] == score
    if availability == 'always_null':
        with pytest.raises(Rejected, match='Private judge score'):
            public_terminal_experience(dict(episode, public_feedback=1))
    if availability == 'optional':
        assert public_terminal_experience(dict(episode, public_feedback=None))['score'] is None


def test_hotpot_feedback_reaches_reviewer_evolver_and_repair_wire(tmp_path):
    from phase1_codegen.protocol import public_feedback_contract
    from rsi_paired.workflow import ContractError

    key = 'environment.feedback'
    contract = public_feedback_contract('hotpotqa')
    def handle(role, request):
        body = json.loads(request['messages'][-1]['content'])
        if role == 'rsi_diagnose':
            assert body['evidence'][key] == contract
            return dict(checked_facts=[], findings=[dict(evidence_ids=[key],
                        interpretation='This public interface supplies no correctness labels.',
                        judgment='insufficient_evidence')])
        if role == 'rsi_plan_group':
            shown = body['public_evidence']
            assert key in shown['evidence_ids']
            assert shown['observations'][key] == contract
            result = plan(BASELINE_SOURCE)
            result['hypotheses'][0]['experience_source'] = 'no_prior_experience'
            return result
        if role == 'rsi_propose':
            assert body['public_evidence']['inquiry'][key] == contract
            assert key in body['public_evidence']['evidence_ids'] and body['own_contract_error']
            return {'source': BASELINE_SOURCE}
        shown = body['public_evidence']
        assert shown[key] == contract
        if role.endswith('_reflect'):
            from rsi_paired.v5_roles import validate_reflection
            assert key not in shown['evidence_ids'] and key not in shown['observations']
            reply = dict(strategy_action='retain', reason='Only the parent was proposed.',
                         next_strategy='Ground candidate writes in public feedback.',
                         evidence_ids=['proposal_groups', key])
            with pytest.raises(ContractError):
                validate_reflection(reply, shown)
            return dict(reply, evidence_ids=['proposal_groups', 'confirm'])
        assert key in shown['evidence_ids']
        reading = list(quotes(shown['development_evidence']))[:1]
        if role.endswith('decide'):
            value = dict(checked_facts=reading, should_update=True, reason='Use public observations.',
                         evidence_ids=[key], expected_effect='Ground hypotheses in public information.')
            if role == 'rsi_reviewer_decide':
                value['assessments'] = [dict(claim_id='c1', observation_verdict='unsettled',
                    warranted_judgment='insufficient_evidence', warranted_rationale='Limited synthetic panel.',
                    judgment='unresolved', rationale='Synthetic comparison.', evidence_ids=[key])]
            return value
        return dict(checked_facts=reading, edit={'prompt': 'Check the public terminal feedback contract.'})

    adapter, journal, _, calls = fixture(tmp_path, handle)
    adapter.typed = True
    adapter.api.native.environment = 'hotpotqa'
    adapter.families = adapter.api.registered_families = ('hotpotqa',)
    adapter.api.config['inquiry_mode'] = ['evidence', 'explore']
    roles = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    adapter.generate_groups(journal, roles_by_branch={'old': roles}, mother_source=BASELINE_SOURCE,
                            mother_memory={}, evidence=dict(history=[], feedback=None), seed=13, ledger=[])
    packet = _read(journal.root / 'proposal_packets/O.json')
    hypothesis = dict(change='Amend terminal storage.', expected_behavior='A changed write.', evidence_ids=[key])
    adapter.api.propose_hypothesis(INITIAL_STRATEGY, BASELINE_SOURCE, packet, 13, BASELINE_SOURCE,
                                   'Synthetic repair.', 0, hypothesis)
    final = feedback()
    final['confirm']['m'][0]['family'] = 'hotpotqa'
    result = adapter.revise_roles(journal, arm='D', retained_roles=roles, feedback=final, seed=13)
    assert result['pending']
    assert {r['response_format']['json_schema']['name'] for r in calls} == {
        'rsi_diagnose', 'rsi_plan_group', 'rsi_propose', 'rsi_decide', 'rsi_revise',
        'rsi_evolver_reflect', 'rsi_reviewer_reflect', 'rsi_reviewer_decide', 'rsi_reviewer_revise'}


def test_feedback_contract_alone_does_not_establish_a_reviewer_defect():
    from phase1_codegen.protocol import public_feedback_contract
    from rsi_paired.roles import _review_findings
    from rsi_paired.v5_role_facts import scoped_facts
    from rsi_paired.workflow import ContractError

    key = 'environment.feedback'
    evidence = {key: public_feedback_contract('hotpotqa'), 'parent.source': 'synthetic',
                'development_evidence': scoped_facts('round_open', 'fixture', {}, [])}
    finding = dict(evidence_ids=[key], interpretation='Feedback for this task is hidden.',
                   judgment='insufficient_evidence')
    def diagnose(**changes):
        return _review_findings(dict(checked_facts=[], findings=[dict(finding, **changes)]), evidence)
    assert diagnose()['findings'][0]['fact_ids'] == []
    with pytest.raises(ContractError, match='contract alone'):
        diagnose(judgment='supported_defect')
    backed = diagnose(judgment='supported_defect', evidence_ids=[key, 'parent.source'])
    assert backed['findings'][0]['evidence_ids'] == [key, 'parent.source']
