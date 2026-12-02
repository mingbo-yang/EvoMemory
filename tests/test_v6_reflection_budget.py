"""Synthetic round-end model failures use their own budget, independent of scored selection."""
from copy import deepcopy
import json

import pytest

from rsi_paired import v5_roles, v6_roles
from rsi_paired.v6_workflow import evolve_round
from rsi_paired.workflow import InfrastructurePending, _read, digest
from tests.test_v6_roles import BASELINE_SOURCE, INITIAL_REVIEWER, INITIAL_STRATEGY, diagnose, fixture, plan
from tests.test_v6_workflow import NativeFixture


PENDING_INSTRUCTION = 'Inspect the synthetic storage change before deciding.'


def experiment(stage, *, final, disconnect=False):
    old = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    new = deepcopy(old)
    new['evolver']['propose']['prompt'] = PENDING_INSTRUCTION
    child = BASELINE_SOURCE + '\n# new synthetic child'
    sent_reflections = []

    def handle(role, request):
        system, user = request['messages']
        if role == 'rsi_diagnose':
            return diagnose(json.loads(user['content']))
        source = child if PENDING_INSTRUCTION in system['content'] else BASELINE_SOURCE + '\n# old synthetic child'
        if role == 'rsi_plan_group':
            output = plan(source)
            first = output['hypotheses'][0]
            output['hypotheses'].extend([dict(first, change='Explore a second change.'), dict(first, change='Explore a third change.')])
            return output
        if role == 'rsi_propose':
            return dict(source=source)
        assert role.endswith('_reflect'), role
        sent_reflections.append(role)
        ids = ['proposal_groups', 'confirm']
        if role == 'rsi_evolver_reflect':
            assert json.loads(user['content'])['current_strategy'] == new['evolver']
            if disconnect and sent_reflections.count(role) == 1:
                raise ConnectionError('Synthetic connection interrupted')
            ids = ['proposal_groups']
        return dict(reason='Copies occurred.', strategy_action='retain', next_strategy='Attempt a distinct edit.', evidence_ids=ids)

    class Native(NativeFixture):
        def evaluate(self, source, *args, **kwargs):
            return super().evaluate('child' if source == child else source, *args, **kwargs)

    roles, _, _, _ = fixture(stage, handle)
    native = Native()
    roles.api.fingerprint = native.fingerprint
    state = dict(arm='D', mechanism=BASELINE_SOURCE, memory={}, history=[], ledger=[], **old,
                 pending=dict(effective_round=2, roles=new, base_hash=digest(old)))
    panel = dict(seed=42, bootstrap=[], rounds=[dict(screen=[{'id': f's{i}'}], confirm=[{'id': f'c{i}'}])
                                               for i in range(2 if final else 3)])
    def run():
        return evolve_round(stage, panel, 'D', 1, state, None, roles.api, native, roles)
    return run, new, child, sent_reflections, native


@pytest.mark.parametrize('final', [False, True])
def test_invalid_reflection_commits_the_scored_winners_even_on_last_round(tmp_path, final):
    run, new, child, sends, native = experiment(tmp_path, final=final)
    result = run()
    batch = tmp_path / 'batch'
    assert result['mechanism'] == child and result['evolver'] == new['evolver'] and result['pending'] is None
    assert _read(batch / 'decision.json')['retained_branch'] == 'pending'
    assert _read(batch / 'commit.json')['state'] == result
    receipt = _read(batch / 'duplicate_reflections/round_end.json')
    assert receipt['status'] == 'reflection_invalid' and receipt['roles']['reviewer']['response']
    failures = receipt['roles']['evolver']['attempts']
    assert len(failures) == 2
    for index, failure in enumerate(failures):
        assert failure['job'].endswith('/' + str(index))
        assert 'independent observation' in failure['error']
        raw = _read(tmp_path / failure['raw_response'])
        assert digest(raw) == failure['response_hash']
        assert json.loads(raw['choices'][0]['message']['content'])['evidence_ids'] == ['proposal_groups']
        assert [row['status'] for row in failure['costs']] == ['received']
    native_calls = len(native.calls)
    assert run() == result and len(native.calls) == native_calls
    assert sends == ['rsi_reviewer_reflect', 'rsi_evolver_reflect', 'rsi_evolver_reflect']


def test_unknown_send_remains_pending_and_reuses_its_output_slot(tmp_path):
    run, _, _, _, _ = experiment(tmp_path, final=False, disconnect=True)
    with pytest.raises(InfrastructurePending, match='connection interrupted'):
        run()
    assert not (tmp_path / 'batch/commit.json').exists()
    assert run()['pending'] is None
    failed = _read(tmp_path / 'batch/duplicate_reflections/round_end.json')['roles']['evolver']['attempts']
    assert len(failed) == 2
    assert [r['status'] for r in failed[0]['costs']] == ['infrastructure_pending', 'received']


def test_old_over_budget_failures_are_all_retained_without_another_send(tmp_path, monkeypatch):
    run, _, _, sends, _ = experiment(tmp_path, final=False)
    with monkeypatch.context() as legacy:
        legacy.setattr(v6_roles, 'collect_round_reflections', lambda j, c, p, f, r:
                       v5_roles.collect_reflections(j, 'round_end', c, p, f, r))
        for _ in range(2):
            with pytest.raises(InfrastructurePending, match='requires correction'):
                run()
    original = list(sends)
    assert run()['pending'] is None and sends == original
    failed = _read(tmp_path / 'batch/duplicate_reflections/round_end.json')['roles']['evolver']['attempts']
    assert len(failed) == 4
