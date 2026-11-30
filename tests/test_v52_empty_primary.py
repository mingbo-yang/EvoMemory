"""A qualified comparison is required for primary rollouts in v5.2."""
import json

import pytest

from rsi_paired.audit import audit_run
from rsi_paired.panel import MIXED_FAMILIES, V52_SMOKE
from rsi_paired.runner import initial_state
from rsi_paired.v5_groups import PRIMARY_SKIP_REASON
from rsi_paired.workflow import digest, run_batch
from tests.test_rsi_workflow import state
from tests.test_v51_resource_repair import StorageFixture
from tests.test_v5_groups import hypothesis


class PrimaryFixture(StorageFixture):
    def __init__(self, primary_source, correction=None, revise=False):
        super().__init__('preflight', correction)
        self.primary_source = primary_source
        self.update = {'reviewer', 'evolver'} if revise else set()
        self.scores.update(fresh=5, corrected=5)
        self.reflections = []
        self.reviews = []

    def plan_group(self, policy, parent, packet, seed, **kwargs):
        prefix = self.job.parent.parent.name
        source = {'P': self.primary_source, 'O': parent, 'N': 'fresh'}[prefix]
        return dict(hypotheses=[hypothesis(0)] if source is not None else [], source=source,
                    alternative=None, retain_reason='' if source else 'No supported mechanism change.',
                    public_hash=digest(packet), loaded_evolver_hash=digest(policy))

    def decide_component(self, role, policy, packet):
        decision = super().decide_component(role, policy, packet)
        return dict(decision, evidence_ids=['pre.diagnosis', 'primary.proposal_groups'])

    def reflect_duplicate(self, role, policy, facts, prior_error):
        self.reflections.append(role)
        return dict(reason='Proposed source copied the parent.', next_strategy='Verify behavioral difference.',
                    strategy_action='revise', evidence_ids=[facts['required_group_citation'], 'pre.diagnosis'])

    def revise_component(self, role, policy, packet, *, decision=None):
        if role == 'evolver':
            assert decision['should_update']
        return super().revise_component(role, policy, packet)

    def review(self, mechanism, records):
        self.reviews.append('meta' if 'retained' in records else 'primary')
        return super().review(mechanism, records)


def run(root, adapter):
    start = dict(state(), arm='D', reviewer=initial_state('D')['reviewer'])
    panels = {phase: [dict(id=f'{phase}-{f}', group_id=f'{phase}-{f}', family=f) for f in MIXED_FAMILIES]
              for phase in ('learning', 'primary', 'meta')}
    return run_batch(root / 'batch', adapter=adapter, state=start, panels=panels, protocol=V52_SMOKE)


@pytest.mark.parametrize('source,correction', [(None, None), ('original', None), ('oversized', 'still-big'),
                                              ('oversized', 'original')])
def test_parent_only_skips_native_primary_and_review(tmp_path, source, correction):
    adapter = PrimaryFixture(source, correction)
    result = run(tmp_path, adapter)
    event = result['history'][-1]
    assert event['status'] == 'not_triggered' and event['selected'] == 'parent'
    assert event['memory_selection']['primary']['score'] is None
    assert event['memory_selection']['primary']['reason'] == PRIMARY_SKIP_REASON
    assert not adapter.evals and not adapter.reviews
    assert adapter.decisions == ['reviewer', 'evolver']
    for packet in adapter.decision_evidence.values():
        assert 'pre.recent_learning' in packet['evidence_ids']
        assert 'post.review' not in packet['evidence_ids']
        assert packet['primary_execution']['native_task_instances'] == 0
        assert 'evaluation' not in packet['primary']['parent']
    if source == 'original':
        assert adapter.reflections == ['reviewer', 'evolver']
    report = audit_run(tmp_path)
    assert report['status'] == 'verified_workflow_only', report['findings']
    assert run(tmp_path, adapter) == result and not adapter.evals
    execution = tmp_path / 'batch/primary_execution.json'
    tampered = json.loads(execution.read_text())
    tampered['native_task_instances'] = 6
    execution.write_text(json.dumps(tampered))
    assert audit_run(tmp_path)['status'] == 'audit_failed'


@pytest.mark.parametrize('source,correction', [('fresh', None), ('oversized', 'corrected')])
def test_eligible_candidate_still_runs_parent_comparison(tmp_path, source, correction):
    adapter = PrimaryFixture(source, correction)
    result = run(tmp_path, adapter)
    assert adapter.evals == [('primary', 'original'), ('primary', correction or source)]
    assert adapter.reviews == ['primary']
    assert result['history'][-1]['selected'] == 'P1'
    report = audit_run(tmp_path)
    assert report['status'] == 'verified_workflow_only', report['findings']


def test_roles_can_request_paired_evaluation_after_skip(tmp_path):
    adapter = PrimaryFixture(None, revise=True)
    result = run(tmp_path, adapter)
    event = result['history'][-1]
    assert adapter.evals == [('meta', 'original'), ('meta', 'fresh')]
    assert adapter.reviews == ['meta']
    assert adapter.revisions == ['reviewer', 'evolver']
    assert event['status'] == 'paired_complete' and event['adopted']
    assert event['old_offspring_count'] == 3 and event['new_offspring_count'] == 5
    report = audit_run(tmp_path)
    assert report['status'] == 'verified_workflow_only', report['findings']


def test_paired_diagnoses_can_display_unscored_parent():
    from rsi_paired.coevolution_roles import mixed_review_view

    raw = {
        'parent.source': 'parent',
        'primary.parent': {'valid': True, 'source': 'parent', 'success_count': None},
        'primary.P1': {'valid': False, 'source': 'candidate', 'success_count': None, 'error': 'over budget'},
    }
    body, _ = mixed_review_view(raw)
    assert body['panel_tasks'] == []
    displayed = body['evidence']
    assert displayed['mixed.family_outcomes']['candidates'] == {'primary.parent': None, 'primary.P1': None}
    assert displayed['primary.P1']['error'] == 'over budget'


def test_v52_registration_preserves_formal_task_table(tmp_path, monkeypatch):
    from rsi_paired.coevolution_panel import validate_coevolution_manifest
    from rsi_paired.panel import V52_FORMAL
    from rsi_paired.v5_panel import register_v5
    from tests.test_mixed_panel import synthetic_mixed_manifest

    original = synthetic_mixed_manifest(tmp_path, monkeypatch)
    registered = register_v5(original, skip_empty_primary=True)
    assert registered['protocol'] == V52_FORMAL
    assert all(registered[k] == original[k] for k in ('batches', 'selection', 'final', 'seed'))
    validate_coevolution_manifest(registered)
    registered.pop('primary_policy')
    with pytest.raises(ValueError, match='primary policy'):
        validate_coevolution_manifest(registered)
