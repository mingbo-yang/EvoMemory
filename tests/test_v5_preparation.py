"""Engineering-only pressure checks and execution reuse (no server or game download)."""
from copy import deepcopy
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from phase1_codegen.hooks import HookLimits, HookSession
from phase1_codegen.memory import CodeMemory
from phase1_codegen.program import Program
from phase1_codegen.protocol import WRITE_FIELDS
from rsi_paired.native import Native
from rsi_paired.v5_preparation import prepare_unique, pressure_samples, pressure_test
from rsi_paired.workflow import _Journal, digest


STORE = """def on_event(state, event, context):
    if event["type"] == "task_end":
        state = dict(state)
        state[context["task_id"]] = event["experience"]["goal"]
    return {"state": state, "session": {}, "memory": None}
"""
INJECT = """def on_event(state, event, context):
    return {"state": state, "session": {}, "memory": [{"id": "x", "experience": "visible text"}]}
"""


class Tokens:
    def count(self, s):
        return len(s)

    def clip(self, s, n):
        return s[:n]


def synthetic():
    episode = dict(task_id='training/a', family='cool', environment='alfworld', phase='learning', goal='fixed goal',
                   score=1, error=None, history=[])
    terminal = {k: episode[k] for k in WRITE_FIELDS if k in episode}
    episode['memory_hook'] = dict(events=[
        {'status': 'valid', 'event': {'type': 'task_start', 'visible': {'goal': episode['goal']}, 'step': 0}},
        {'status': 'valid', 'event': {'type': 'task_end', 'experience': terminal, 'step': 0}}])
    row = dict(family='cool', phase='learning', episode_hash=digest(episode), task_id=episode['task_id'],
               evidence={'events': 2})
    native = object.__new__(Native)
    native.tokenizer = Tokens()
    native.capabilities = None
    native._learning_episode = lambda _: deepcopy(episode)
    return native, [row]


def initial_bank(native, source, row):
    bank = native._bank(Program(source), {}, 'cool')
    episode = native._learning_episode(row)
    session = HookSession(bank, dict(id=row['task_id'], family='cool', environment='alfworld'), allow_write=True)
    session.emit('task_start', {'step': 0, 'visible': {}})
    session.finish(episode)
    session.publish()
    return {'cool': bank.export_snapshot()}


def test_qualifying_three_unseen_tasks_never_change_the_real_bank(monkeypatch):
    native, ledger = synthetic()
    monkeypatch.setattr(CodeMemory, 'capacity', 147)
    bank = initial_bank(native, STORE, ledger[0])
    before = deepcopy(bank)
    result = pressure_test(native, STORE, bank, ledger)
    assert result['status'] == 'rejected'
    assert len(result['samples']) == 3
    assert len({r['task_id'] for r in result['samples']}) == 3
    bad = result['first_violation']
    assert bad['event'] == 'task_end' and bad['counter'] == 'stored_tokens' and bad['used'] > bad['limit'] == 147
    assert bank == before


def test_injection_infrastructure_and_passing_cases_are_separate(monkeypatch):
    native, ledger = synthetic()
    bank = initial_bank(native, INJECT, ledger[0])
    good = pressure_test(native, INJECT, bank, ledger)
    assert good['status'] == 'passed' and len(good['samples']) == 3
    monkeypatch.setattr(HookLimits, 'for_environment', classmethod(lambda cls, _: cls(injected_tokens=1)))
    bad = pressure_test(native, INJECT, bank, ledger)
    assert bad['first_violation']['counter'] == 'injected_tokens'
    assert bad['first_violation']['event'] == 'task_start'
    assert bad['first_violation']['used'] > bad['first_violation']['limit'] == 1
    native._learning_episode = Mock(side_effect=RuntimeError('archive unavailable'))
    with pytest.raises(RuntimeError, match='archive unavailable'):
        pressure_test(native, INJECT, bank, ledger)


def test_long_training_fixtures_have_stable_order():
    _, rows = synthetic()
    samples = [dict(rows[0], task_id=str(i), evidence={'events': n}) for i, n in enumerate([3, 8, 8, 6])]
    assert [x['task_id'] for _, group in pressure_samples(samples) for x in group] == ['1', '2', '3']


def test_preparation_is_isolated_deduplicated_and_crash_resumable(tmp_path):
    barrier = Barrier(2, timeout=5)
    calls = []
    def run(stage, path, args):
        source = args[0]
        calls.append((stage, source))
        if stage == 'preparation':
            barrier.wait()
            (path/'attempt').mkdir(parents=True)
            return {'cool': {'state': source}}
        return ({'status': 'passed'} if source == 'good' else
                {'status': 'rejected', 'first_violation': dict(counter='stored_tokens', used=2, limit=1,
                                                                family='cool', event='task_end', step=1)})
    adapter = SimpleNamespace(candidate_workers=4, prepare_isolated=run)
    j = _Journal(tmp_path, adapter, 2)
    rows = {s: {'valid': True, 'source': p} for s, p in zip('12345', ['good', 'bad', 'good', 'bad', 'parent'])}
    for _ in range(2):
        records = deepcopy(rows)
        prepared = {}
        prepare_unique(adapter, j, prepared, records, 'parent', 'mother', {'cool': {}}, [])
        assert sorted(prepared) == sorted([digest('parent'), digest('good')])
        assert records['4']['valid'] is False and records['2']['rejection_stage'] == 'preflight'
        assert records['4']['success_count'] is None and records['3']['valid']
    assert sorted(calls) == sorted([(a, b) for a in ('preparation', 'preflight') for b in ('good', 'bad')])
    assert not (tmp_path/'jobs'/'preparation'/digest('parent')).exists()
