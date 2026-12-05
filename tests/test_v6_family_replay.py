"""Synthetic two-family CPU replay using published native records and real isolated hooks."""
import json
import shutil

import pytest

from rsi_paired.workflow import ContractError
from tests.core.test_program_capabilities import FakeBroker
from tests.test_v51_storage_budget import CharacterTokens
from tests.test_v6_native import SOURCE, runtime, task


REPLAY_WORKERS = 'EVOMEMORY_REPLAY_WORKERS'
CANDIDATE = SOURCE.replace('state["ids"] = state', 'state["revision"] = 2\n        state["ids"] = state')


def read(job, name):
    return json.loads((job / name).read_bytes())


def parallel_attempt(job):
    receipt, = job.glob('replay-parallel-attempt-*.json')
    return json.loads(receipt.read_bytes())


def counters(costs):
    return {family: {k: v for k, v in stats.items() if not k.endswith('_seconds')}
            for family, stats in costs.items()}


def history(runtime, root):
    native, actor_calls = runtime
    native.native.tokenizer = CharacterTokens()
    families = [('b-cool', 'cool'), ('b-heat', 'heat'), ('ok-heat', 'heat'),
                ('reject-earlier', 'heat'), ('reject-later', 'cool'), ('ok-cool', 'cool')]
    tasks = [dict(task(name), family=family) for name, family in families]
    boot = native.boot(SOURCE, tasks[:2], [1, 2], job=root/'boot')
    ledger = native.publish(boot, job=root/'boot')
    confirm = native.evaluate(SOURCE, boot['memory'], tasks[2:], [3, 4, 5, 6],
                              job=root/'confirm', stage='revalidation')
    ledger += native.publish(confirm, job=root/'confirm')
    assert actor_calls == [name for name, _ in families]
    return native, confirm['memory'], ledger


def test_family_replay_matches_serial_and_preserves_resume_boundaries(runtime, tmp_path, monkeypatch):
    native, memory, ledger = history(runtime, tmp_path)
    serial, parallel = tmp_path/'serial', tmp_path/'parallel'
    results = []
    for workers, job in [(1, serial), (2, parallel)]:
        monkeypatch.setenv(REPLAY_WORKERS, str(workers))
        results.append(native.prepare(CANDIDATE, SOURCE, memory, ledger, job=job))

    attempt = parallel_attempt(parallel)
    assert attempt['workers'] == attempt['max_in_flight'] == 2
    assert attempt['status'] == 'completed' and attempt['discarded'] == []
    assert not list(serial.glob('replay-parallel-attempt-*.json'))
    assert results[0] == results[1]
    assert json.loads(results[1]['heat']['state_wire']) == {
        'revision': 2, 'ids': ['b-heat', 'ok-heat', 'reject-earlier']}
    assert json.loads(results[1]['cool']['state_wire']) == {
        'revision': 2, 'ids': ['b-cool', 'reject-later', 'ok-cool']}
    expected_timing = read(serial, 'replay-timing.json')
    assert counters(read(parallel, 'replay-timing.json')['costs']) == counters(expected_timing['costs'])
    old, new = (read(job, 'replay-checkpoint.json') for job in (serial, parallel))
    assert old['binding'] == new['binding']
    assert old['progress']['completed'] == new['progress']['completed'] == 2
    assert old['progress']['banks'] == new['progress']['banks']
    assert counters(old['progress']['costs']) == counters(new['progress']['costs'])

    # Continue either scheduler's untouched publication receipt with the other one.
    for workers, saved in [(2, serial), (1, parallel)]:
        resumed = tmp_path/f'resumed-{workers}'
        resumed.mkdir()
        shutil.copyfile(saved/'replay-checkpoint.json', resumed/'replay-checkpoint.json')
        monkeypatch.setenv(REPLAY_WORKERS, str(workers))
        actual = native.prepare(CANDIDATE, SOURCE, memory, ledger, job=resumed)
        timing = read(resumed, 'replay-timing.json')
        assert actual == results[0] and timing['resumed_from'] == 2 and timing['completed'] == 6
        assert counters(timing['costs']) == counters(expected_timing['costs'])

    monkeypatch.setenv(REPLAY_WORKERS, '2')
    interrupted = tmp_path/'interrupted'
    episode_path = native.archive/'episodes'/(ledger[3]['episode_hash'] + '.json')
    withheld = episode_path.rename(episode_path.with_suffix('.withheld'))
    with pytest.raises(FileNotFoundError):
        native.prepare(CANDIDATE, SOURCE, memory, ledger, job=interrupted)
    assert read(interrupted, 'replay-checkpoint.json')['progress']['completed'] == 2
    assert parallel_attempt(interrupted)['status'] == 'interrupted'
    assert not (interrupted/'replay-rejection.json').exists()
    withheld.rename(episode_path)
    assert native.prepare(CANDIDATE, SOURCE, memory, ledger, job=interrupted) == results[0]
    assert read(interrupted, 'replay-timing.json')['resumed_from'] == 2
    attempts = [json.loads(file.read_bytes()) for file in interrupted.glob('replay-parallel-attempt-*.json')]
    assert sorted(a['status'] for a in attempts) == ['completed', 'interrupted']

    with pytest.raises(ValueError, match='registered candidate'):
        native.prepare(CANDIDATE + '\n', SOURCE, memory, ledger, job=parallel)
    # All archive bytes, including the prefix reused from a sealed checkpoint, are verified.
    (native.archive/'episodes'/(ledger[0]['episode_hash'] + '.json')).write_bytes(b'{}')
    with pytest.raises(ValueError, match='hash'):
        native.prepare(CANDIDATE, SOURCE, memory, ledger, job=parallel)
    assert len(runtime[1]) == 6


def test_resource_rejection_uses_first_ledger_position_across_families(runtime, tmp_path, monkeypatch):
    native, memory, ledger = history(runtime, tmp_path)
    candidate = ('# memory_capacity_tokens: {"cool":4096,"heat":4096}\n' +
                 CANDIDATE.replace('if task == "rollback":\n            return state["absent"]',
                                   'if task.startswith("reject"):\n            state["large"] = "x" * 5000'))
    receipts = []
    timings = []
    for workers in (1, 2):
        monkeypatch.setenv(REPLAY_WORKERS, str(workers))
        job = tmp_path/f'failure-{workers}'
        with pytest.raises(ContractError) as exc:
            native.prepare(candidate, SOURCE, memory, ledger, job=job)
        receipts.append(read(job, 'replay-rejection.json'))
        timings.append(read(job, 'replay-timing.json'))
        assert exc.value.budget_violation['family'] == 'heat'
        assert exc.value.budget_violation['counter'] == 'stored_tokens'
        assert read(job, 'replay-checkpoint.json')['progress']['completed'] == 2
    attempt = parallel_attempt(tmp_path/'failure-2')
    assert attempt['status'] == 'interrupted'
    for item in attempt['discarded']:
        assert item['task_id'] in {row['task_id'] for row in ledger[4:]}
        if not item['cancelled']:
            assert item['read_seconds'] >= 0 and item['replay_seconds'] >= 0
            assert isinstance(item['cost_delta'], dict)
    assert receipts[0] == receipts[1]
    assert receipts[1]['task_id'] == 'reject-earlier' and receipts[1]['episode_hash'] == ledger[3]['episode_hash']
    assert timings[0]['completed'] == timings[1]['completed'] == 3
    assert counters(timings[0]['costs']) == counters(timings[1]['costs'])
    assert len(runtime[1]) == 6


def test_hook_with_capabilities_calls_broker_exactly_once_in_ledger_order(runtime, tmp_path, monkeypatch):
    class Broker(FakeBroker):
        environment = 'alfworld'

        def describe(self):
            return []

    broker = Broker()
    runtime[0].native.capabilities = broker
    native, memory, ledger = history(runtime, tmp_path)
    candidate = CANDIDATE.replace('state["revision"] = 2',
                                  'state["answer"] = model_call("synthetic", {"task": task})')
    monkeypatch.setenv(REPLAY_WORKERS, '2')
    native.prepare(candidate, SOURCE, memory, ledger, job=tmp_path/'model-capabilities')
    assert not list((tmp_path/'model-capabilities').glob('replay-parallel-attempt-*.json'))
    assert [call['payload']['task'] for call in broker.calls] == [r['task_id'] for r in ledger]
    assert len(runtime[1]) == 6


@pytest.mark.parametrize('expression', [
    'event["budget_remaining"]',
    'event.get("budget_remaining", {})',
    'event[context["task_id"]]',
    'dict(event)',
    'list(event.items())',
    'model_call("synthetic", {})',
])
def test_time_budget_and_model_capability_access_preserve_serial_order(expression):
    from rsi_paired.family_replay import eligible

    source = CANDIDATE.replace('state["revision"] = 2', 'state["observed"] = ' + expression)
    assert eligible(CANDIDATE)
    assert not eligible(source)
