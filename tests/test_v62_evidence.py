"""v6.2 role bindings and paired observational summaries on synthetic public inputs."""
from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator

from phase1_codegen.program import BASELINE_SOURCE, Program
from rsi_paired.coevolution_roles import INITIAL_REVIEWER, mixed_review_view
from rsi_paired.roles import INITIAL_STRATEGY, _review_findings
from rsi_paired.v5_role_facts import checks_schema, scoped_facts, checked_measurements
from rsi_paired.v6_roles import _feedback_view, _panel_facts
from rsi_paired.workflow import ContractError
from tests.test_v6_roles import fixture, plan, row


def test_real_role_packets_preserve_full_panel_and_witness_scope(tmp_path):
    adapter, journal, _, _ = fixture(tmp_path, lambda *_: plan(None))
    adapter.typed = True
    packets = []
    base = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    pending = deepcopy(base)
    pending['reviewer']['prompt'] = 'Study evidence from actual deliveries.'
    def inspect(reviewer, public, correction=None):
        shown, _ = mixed_review_view(public)
        visible = shown['evidence']
        packet = visible['development_evidence']
        packets.append(packet)
        fact = packet['family_scores']['learning']['cool']
        cases = visible['learning.cool']
        assert (fact['successes'], fact['tasks']) == (44, 60)
        assert cases['scores'] == '01' or cases['scores'] == '10'
        assert cases['full_learning'] == fact and len(cases['record_fact_ids']) == 2
        assert visible['mixed.family_outcomes']['learning']['cool'] == fact
        assert not list(Draft202012Validator(checks_schema(packet)).iter_errors([fact['id']]))
        forged = [dict(id=fact['id'], family='cool', value='success')]
        assert list(Draft202012Validator(checks_schema(packet)).iter_errors(forged))
        with pytest.raises(ContractError):
            checked_measurements(forged, packet)
        result = _review_findings(dict(checked_facts=[fact['id']], findings=[
            dict(judgment='insufficient_evidence', interpretation='Investigate memory ordering.',
                 evidence_ids=[fact['id']])]), visible)
        assert result['checked_facts'][0]['value'] == '44/60'
        from rsi_paired.workflow import digest
        return dict(evidence_hash=digest(shown), reviewer_policy_hash=digest(reviewer), findings=[])
    adapter.api._diagnose_policy = inspect
    ledger = [dict(row(i, score=int(i<44)), publication='a', program_hash=Program(BASELINE_SOURCE).hash)
              for i in range(60)]
    adapter.generate_groups(journal, roles_by_branch={'old':base,'pending':pending}, mother_source=BASELINE_SOURCE,
                            mother_memory={}, evidence=dict(history=[], feedback=None), seed=11, ledger=ledger)
    assert len(packets) == 2 and packets[0] == packets[1]


def test_host_comparison_flips_with_paired_scores():
    families = ('cool',)
    def measure(parent, child):
        mechanism = {key: dict(labels=[label], source_hash=key, pre_memory_hash=key)
                     for key, label in [('a','parent'),('b','O1')]}
        rows = lambda values: [row(i, score=v) for i,v in enumerate(values)]
        feedback = dict(mechanisms=mechanism, screen={}, confirm={'a':rows(parent), 'b':rows(child)},
                        shortlist=dict(parent='a'), decision={}, retained_branch='old')
        view = _feedback_view(feedback, families=families)
        panels, comparisons = _panel_facts(view)
        return scoped_facts('round_end', view['feedback_hash'], panels, [], comparisons=comparisons)
    left = measure([0,1,0], [1,1,0])
    right = measure([1,1,0], [0,1,0])
    name = 'confirm.O1.cool'
    assert left['comparisons'][name]['direction'] == 'win'
    assert right['comparisons'][name]['delta'] == -1
    with pytest.raises(ContractError):
        checked_measurements([left['comparisons'][name]['id']], right)


def test_scoped_finding_references_resolve_to_exact_inquiry_only_case():
    from rsi_paired.v5_role_facts import bind_cases, expand_finding
    from rsi_paired.roles import _format
    witness, other = row(1), row(2)
    facts = scoped_facts('round_open', 'test', {}, [witness], inquiry_cases=[other])
    cases = {'inquiry.cool.success': other}
    evidence = bind_cases({'learning.cool': {'tasks': [witness['task_id']]}, **cases}, facts, cases)
    selected = next(r['id'] for r in facts['records'] if r['task_id'] == other['task_id'])
    result = expand_finding(dict(evidence_ids=[selected]), evidence)
    assert result == dict(evidence_ids=['inquiry.cool.success'], fact_ids=[selected])
    props = _format('diagnose', dict(evidence=evidence))['json_schema']['schema']
    allowed = props['properties']['findings']['items']['properties']
    assert 'fact_ids' not in allowed and selected in allowed['evidence_ids']['items']['enum']
    assert 'learning.cool' not in allowed['evidence_ids']['items']['enum']


def test_failed_native_behavior_and_three_preselected_positions(monkeypatch):
    from types import SimpleNamespace
    from rsi_paired import v62_behavior
    sealed = {}
    seen = []
    def fake(batch, key, inputs, screened, indices):
        seen.append(list(indices))
        samples = {}
        for i in indices:
            # Include a failed native episode with no verified Actor request or committed write.
            trace = SimpleNamespace(task=(i, 'search', i, 42), requests=[])
            samples[i] = trace, dict(status='no_committed_write', input_hash=None), dict(outcomes={}, observed_cost={})
        return samples
    monkeypatch.setattr(v62_behavior, '_sample', fake)
    scores = dict(rows=[dict(family='search') for _ in range(60)])
    j = SimpleNamespace(root=None,seal=lambda key,val:sealed.update({key:val}))
    obs = v62_behavior.record_behavior(j, {}, {'p':scores,'c':scores}, 'p')['c']
    assert seen == [[0,30,59],[0,30,59]]
    assert [r['task_id'] for r in obs['samples']] == [0,30,59]
    for sample in obs['samples']:
        assert sample['aligned_actor_requests'] == 0
        assert sample['different_rendered_memory'] is None and sample['different_observed_edits'] is None
    assert 'candidate_behavior/c' in sealed
