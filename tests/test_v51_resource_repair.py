"""Synthetic D round: measured replay/pressure errors, candidate correction, and tamper detection."""
import json

import pytest

from rsi_paired.audit import audit_run
from rsi_paired.panel import MIXED_FAMILIES, V51_SMOKE
from rsi_paired.runner import CoevolutionAdapter, initial_state
from rsi_paired.workflow import ContractError, InfrastructurePending, digest, run_batch
from tests.test_coevolution_workflow import ArmFixture
from tests.test_rsi_workflow import state
from tests.test_v5_groups import hypothesis


class StorageFixture(ArmFixture):
    v5_enabled = True
    candidate_workers = 1
    prepare_candidates = CoevolutionAdapter.prepare_candidates

    def __init__(self, failure, correction, interrupt=False):
        super().__init__('D', [])
        self.failure = failure
        self.correction = correction
        self.corrections = []
        self.interrupt = interrupt
        self.scores.update(original=3, corrected=5)

    def learn(self, mechanism, memory, task, seed):
        bank, row = super().learn(mechanism, memory, task, seed)
        return bank, dict(row, family=task['family'])

    def evaluate(self, source, memory, tasks, seeds):
        return [dict(row, family=t['family']) for t, row in
                zip(tasks, super().evaluate(source, memory, tasks, seeds))]

    def plan_group(self, policy, parent, packet, seed, **kwargs):
        return dict(hypotheses=[hypothesis(0),hypothesis(1)], source='oversized',
                    alternative=None, retain_reason='', public_hash=digest(packet), loaded_evolver_hash=digest(policy))

    def propose_hypothesis(self, policy, parent, packet, seed, previous, error, index, hypothesis, duplicate=None):
        source = 'oversized'
        if error is not None:
            if not self.corrections:
                assert previous == 'oversized' and '16767' in error and '16384' in error and 'cool' in error
            self.corrections.append(error)
            source = (self.correction[len(self.corrections) - 1]
                      if isinstance(self.correction, list) else self.correction)
        return dict(source=source, public_hash=digest(packet), loaded_evolver_hash=digest(policy))

    def prepare_isolated(self, stage, path, args):
        source = args[0]
        fault = source in ('oversized', 'still-big') and self.failure == stage
        detail = dict(family='cool', event='task_end', step=30, counter='stored_tokens', used=16767, limit=16384)
        if stage == 'preparation':
            if fault:
                error = ContractError('Storage budget exceeded')
                error.budget_violation = detail
                raise error
            if self.interrupt and source == 'corrected':
                self.interrupt = False
                raise OSError('simulated worker loss before corrected replay')
            return super().prepare(*args)
        return dict(status='rejected', first_violation=detail) if fault else dict(status='passed')


def execute(root, api):
    start = dict(state(), arm='D', reviewer=initial_state('D')['reviewer'])
    panels = {phase: [dict(id=f'{phase}-{f}', group_id=f'{phase}-{f}', family=f) for f in MIXED_FAMILIES]
              for phase in ('learning','primary','meta')}
    return run_batch(root/'batch', adapter=api, state=start, panels=panels, protocol=V51_SMOKE)


@pytest.mark.parametrize(('failure','correction','selected'), [
    ('preflight','corrected','P1'), ('preparation','corrected','P1'),
    ('preflight','still-big','parent'), ('preflight','oversized','parent'), ('preflight','syntax-bad','parent'),
    ('preflight','original','parent'),
])
def test_storage_repair_reproposal_before_screen(tmp_path, failure, correction, selected):
    api = StorageFixture(failure, correction)
    result = execute(tmp_path, api)
    assert result['history'][-1]['selected'] == selected
    expected_draws = 2 if correction in ('syntax-bad', 'still-big') else 1
    assert len(api.corrections) == expected_draws
    assert [p for _, p in api.evals] == (['original','corrected'] if selected == 'P1' else ['original'])
    b = tmp_path/'batch'
    assert json.loads((b/'slots/P1.json').read_text())['source'] == 'oversized'
    receipt = json.loads((b/'resource_repairs/primary.json').read_text())[digest('oversized')]
    assert receipt['owner'] == 'P1' and receipt['aliases'] == ['P1','P2']
    assert receipt['failure']['stage'] == failure
    if correction == 'still-big':
        assert receipt['replacement_failure']['used'] == 16767
    report = audit_run(tmp_path)
    assert report['status'] == 'verified_workflow_only', report['findings']
    assert execute(tmp_path,api) == result and len(api.corrections) == expected_draws
    path = b/'resource_repairs/primary.json'
    changed = json.loads(path.read_text())
    changed[digest('oversized')]['failure']['used'] += 1
    path.write_text(json.dumps(changed))
    assert audit_run(tmp_path)['status'] == 'audit_failed'


def test_resume_after_correction_reuses_sealed_model_reply(tmp_path):
    api = StorageFixture('preparation', 'corrected', interrupt=True)
    with pytest.raises(InfrastructurePending):
        execute(tmp_path, api)
    assert len(api.corrections) == 1 and not api.evals
    execute(tmp_path, api)
    assert len(api.corrections) == 1
    assert audit_run(tmp_path)['status']=='verified_workflow_only'


@pytest.mark.parametrize('same_replacement', [True, False])
def test_shared_overflow_repairs_both_branches_before_deduplication(tmp_path, same_replacement):
    class Paired(StorageFixture):
        def plan_group(self, policy, parent, packet, seed, **kwargs):
            prefix = self.job.parent.parent.name
            source = parent if prefix == 'P' else 'oversized'
            return dict(hypotheses=[hypothesis(0)], source=source, alternative=None, retain_reason='',
                        public_hash=digest(packet), loaded_evolver_hash=digest(policy))

        def reflect_duplicate(self, role, policy, facts, prior_error):
            return dict(reason='Synthetic initial proposal copied parent.', next_strategy='Inspect implementation.',
                        strategy_action='revise', evidence_ids=[facts['required_group_citation'],'pre.diagnosis'])

        def revise_component(self, role, policy, packet, *, decision=None):
            return super().revise_component(role, policy, packet)

        def propose_hypothesis(self, policy, parent, packet, seed, previous, error, index, hypothesis, duplicate=None):
            if error is not None:
                self.repair_requests.append((self.job.parents[1].name, digest(policy), seed))
            return super().propose_hypothesis(policy, parent, packet, seed, previous, error, index, hypothesis, duplicate)

    api = Paired('preflight', ['corrected', 'corrected' if same_replacement else 'other-corrected'])
    api.repair_requests = []
    api.scores['other-corrected'] = 6
    api.update = {'reviewer','evolver'}
    result = execute(tmp_path, api)
    b = tmp_path/'batch'
    rows = json.loads((b/'meta_results.json').read_text())
    failure = digest('oversized')
    repairs = json.loads((b/'resource_repairs/meta.json').read_text())
    assert set(repairs) == {f'O-{failure}', f'N-{failure}'}
    assert len(api.repair_requests) == 2
    assert {identity for identity, _, _ in api.repair_requests} == set(repairs)
    assert len({policy for _, policy, _ in api.repair_requests}) == 2
    assert len({seed for _, _, seed in api.repair_requests}) == 1
    for arm in ('O', 'N'):
        row = rows[arm + '1']
        assert row['valid'] and row['resource_repair'] == repairs[f'{arm}-{failure}']
        assert row['resource_repair']['aliases'] == [arm + '1']
    assert (rows['O1']['eval_key'] == rows['N1']['eval_key']) == same_replacement
    assert [source for _, source in api.evals].count('corrected') == 1
    assert result['history'][-1]['role_selection_reason'] != 'no_comparison'
    assert audit_run(tmp_path)['status'] == 'verified_workflow_only'
    assert execute(tmp_path, api) == result
    assert len(api.repair_requests) == 2


def test_paired_storage_seed_matches_despite_different_slots_and_spent_draws():
    from rsi_paired.v51_resource_repair import repair_binding

    source = 'oversized'
    common = dict(source_hash=digest(source), hypothesis={}, requested_evolver_hash='policy',
                  proposal_context_hash='packet')
    old = dict(common, slot='O1', seed=9, syntax_repairs=2)
    new = dict(common, slot='N3', seed=10, syntax_repairs=0)
    a = repair_binding(old, 'mother', 3, source, 'overflow', paired_seed=42)
    b = repair_binding(new, 'mother', 1, source, 'overflow', paired_seed=42)
    assert a['seed'] == b['seed'] and a['index'] != b['index']


@pytest.mark.parametrize(('spent','corrections','statuses','winner'), [
    (5, [], [], 'parent'),
    (4, ['corrected'], ['corrected'], 'P1'),
    (3, ['still-big','corrected'], ['qualification_rejected','corrected'], 'P1'),
    (2, ['still-big','x-bad','corrected'], ['qualification_rejected','syntax_error','corrected'], 'P1'),
    (2, ['x-bad','y-bad','z-bad'], ['syntax_error']*3, 'parent'),
])
def test_shared_five_draws_include_initial_plan_repair(tmp_path, spent, corrections, statuses, winner):
    class RepairedPlan(StorageFixture):
        plan_failures = 0
        def plan_group(self,*args,**kwargs):
            if self.plan_failures < spent:
                self.plan_failures += 1
                raise ContractError('synthetic invalid plan', draft='partial plan')
            return super().plan_group(*args,**kwargs)
    api = RepairedPlan('preflight', corrections)
    result = execute(tmp_path,api)
    assert result['history'][-1]['selected'] == winner
    assert len(api.corrections) == len(statuses)
    b = tmp_path/'batch'
    receipt = json.loads((b/'resource_repairs/primary.json').read_text())[digest('oversized')]
    assert receipt['syntax_repairs_before'] == spent
    assert receipt['repair_draws_used'] == spent+len(statuses) <= receipt['repair_limit'] == 5
    assert [a['status'] for a in receipt['attempts']] == statuses
    assert [a['index'] for a in receipt['attempts']] == list(range(spent+1,spent+len(statuses)+1))
    assert audit_run(tmp_path)['status']=='verified_workflow_only'


def test_multiple_measured_families_in_one_repair_request(tmp_path):
    class ThreeFamilies(StorageFixture):
        def prepare_isolated(self, stage, path, args):
            result = super().prepare_isolated(stage, path, args)
            if result.get('status')=='rejected':
                result['violations'] = [dict(result['first_violation'], family=f) for f in ('cool','heat','two')]
            return result
    api = ThreeFamilies('preflight','corrected')
    execute(tmp_path,api)
    assert len(api.corrections)==1
    assert all(f in api.corrections[0] for f in ('cool','heat','two'))
    assert audit_run(tmp_path)['status']=='verified_workflow_only'


def test_pressure_probes_later_families_after_a_rejection(monkeypatch):
    from types import SimpleNamespace
    from rsi_paired import v5_preparation
    from tests.test_v5_preparation import STORE
    native = SimpleNamespace(protocol=V51_SMOKE, _bank=lambda *a: None, _learning_episode=lambda row: row)
    families = ('cool','heat','two')
    ledger = [dict(phase='learning', family=f, task_id=f, episode_hash=digest(f)) for f in families]
    bank = {f:{'snapshot_hash':digest(f)} for f in families}
    def overflow(_bank, episode, task_id):
        return dict(status='over_budget', counter='stored_tokens', used=16767, limit=16384,
                    family=episode['family'], event='task_end', step=30)
    monkeypatch.setattr(v5_preparation, '_run_sample', overflow)
    result = v5_preparation.pressure_test(native, STORE, bank, ledger)
    assert result['status']=='rejected'
    assert [x['family'] for x in result['violations']]==list(families)
    assert result['first_violation']==result['samples'][0] and len(result['samples'])==3


@pytest.mark.parametrize(('draw','draft','error'), [
    (1, 'x'*16, 'measured overflow'),
    (2, 'syntax-bad', 'synthetic syntax error'),
    (3, None, 'malformed output without source'),
])
def test_unfittable_storage_repair_envelope_does_not_send(tmp_path, draw, draft, error):
    from tests.test_rsi_roles import roles
    model, calls = roles(tmp_path, {})
    model.context = 8
    model.set_job(tmp_path / f'batch/jobs/storage_repairs/fixture/{draw}/private')
    with pytest.raises(ContractError, match='Previous draft and its provenance do not fit'):
        model._call('propose','test source',dict(public_evidence={'context': 'x'*400},
                    own_contract_error=error, own_draft=draft),11)
    assert not calls
