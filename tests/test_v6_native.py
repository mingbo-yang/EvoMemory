"""Synthetic native transport with real isolated Hook transactions and exact-wire recovery."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from evomem.common import file_hash
from phase1_codegen.hooks import HookSession
from phase1_codegen.policy import Rejected
from rsi_paired.native import Native, _archive_episode, _prefix
from rsi_paired.panel import V6_PROTOCOL
from rsi_paired.v6_native import V6Native, verify_saved_branch
from rsi_paired.workflow import digest
from tests.test_v54_alfworld_goal import GOAL, VISIBLE, Tokens


SOURCE = '''def on_event(state, event, context):
    if event["type"] == "task_end":
        task = event["experience"]["task_id"]
        if task == "rollback":
            return state["absent"]
        state["ids"] = state.get("ids", []) + [task]
    return {"state": state, "session": {}, "memory": None}
'''


def task(name):
    return dict(id=name, environment='alfworld', family='cool',
                archive_member=f'json_2.1.1/train/group/{name}/game.tw-pddl')


@pytest.fixture
def runtime(tmp_path):
    native = object.__new__(Native)
    native.root = tmp_path / 'native'
    native.learning_archive = native.root / 'learning'
    native.protocol, native.fingerprint = V6_PROTOCOL, 'explicitly-synthetic'
    native.tokenizer, native.capabilities = Tokens(), None
    native.engine = SimpleNamespace(check_tasks=lambda rows: None)
    calls = []

    def execute(directory, program, bank, before, task, seed, label):
        calls.append(task['id'])
        session = HookSession(bank, task, allow_write=True)
        session.emit('task_start', {'step': 0, 'visible': VISIBLE})
        ep = dict(task_id=task['id'], family=task['family'], environment='alfworld', synthetic=True,
                  phase=label, seed=seed, program_hash=program.hash, goal=GOAL, history=[],
                  error=None, score=int(task['id'] == 'won'), native_reward_verified=True)
        try:
            session.finish(ep)
            session.publish()
        except Rejected as exc:
            session.abort(str(exc))
            ep.update(score=None, native_reward_verified=False, error='synthetic Hook rejection')
        ep['memory_hook'] = session.summary()
        attempt = directory / 'attempt-0'
        attempt.mkdir()
        canonical, actor = attempt / 'canonical_episodes.jsonl', attempt / 'actor.jsonl'
        canonical.write_text(json.dumps(ep) + '\n')
        actor.touch()
        identity = _archive_episode(attempt, ep, native.root / 'learning' if label == 'learning' and not ep['error'] else None)
        if ep['error']:
            status = 'deployed_learning_hook_failure' if label == 'learning' else 'method_eval_failure'
        else:
            status = 'completed'
            bank.source_log_hash = _prefix(bank.source_log_hash, identity)
        row = dict(task_id=task['id'], family=task['family'], environment='alfworld', status=status,
                   phase=label, score=(0 if ep['error'] and label == 'panel' else ep['score']),
                   native_score=ep['score'], episode_hash=identity, cost={}, error=ep['error'], evidence={})
        return dict(row=row, snapshot=bank.export_snapshot(), episode_wire='episode.json',
                    canonical_hash=file_hash(canonical), actor_hash=file_hash(actor), attempt=attempt.name)

    native._execute = execute
    return V6Native(native, tmp_path / 'published'), calls


def test_ordered_release_and_replay_use_only_the_deployed_revalidation(runtime, tmp_path):
    v6, calls = runtime
    boot_job, screen_job, confirm_job = [tmp_path / j for j in ('boot', 'screen', 'confirm')]
    initial = v6.boot(SOURCE, [task('first')], [1], job=boot_job)
    ledger = v6.publish(initial, job=boot_job)
    candidate = SOURCE.replace('state["ids"] = state', 'state["schema"] = 2\n        state["ids"] = state')
    prepared = v6.prepare(candidate, SOURCE, initial['memory'], ledger, job=tmp_path / 'prepare')
    initial_hash = prepared['cool']['snapshot_hash']
    screen = v6.evaluate(candidate, prepared, [task('screen-only')], [2], job=screen_job)
    with pytest.raises(ValueError, match='Only the full'):
        v6.publish(screen, job=screen_job)
    tasks = [task(name) for name in ('lost', 'rollback', 'won')]
    args = (candidate, prepared, tasks, [3, 4, 5])
    confirmed = v6.evaluate(*args, job=confirm_job, stage='revalidation')
    selected = v6.publish(confirmed, job=confirm_job)
    before = list(calls)
    assert v6.evaluate(*args, job=confirm_job, stage='revalidation') == confirmed
    assert v6.publish(confirmed, job=confirm_job) == selected
    assert selected[0]['snapshot_before'] == initial_hash
    assert [r['native_score'] for r in selected] == [0, None, 1]
    assert [r['committed'] for r in selected] == [True, False, True]
    assert selected[1]['snapshot_before'] == selected[1]['snapshot_after'] == selected[2]['snapshot_before']
    assert selected[0]['native_phase'] == 'panel' and selected[0]['original_phase'] == 'revalidation'
    assert v6.native.verified_learning_evidence(ledger + selected) == ledger + selected
    expected = {'ids': ['first', 'lost', 'won'], 'schema': 2}
    assert json.loads(confirmed['memory']['cool']['state_wire']) == expected
    assert json.loads(screen['memory']['cool']['state_wire']) == {'ids': ['first', 'screen-only'], 'schema': 2}
    assert v6.prepare(candidate, candidate, confirmed['memory'], ledger + selected,
                      job=tmp_path / 'retain') == confirmed['memory']
    revised = candidate.replace('["schema"] = 2', '["schema"] = 3')
    rebuilt = v6.prepare(revised, candidate, confirmed['memory'], ledger + selected, job=tmp_path / 'rebuild')
    assert json.loads(rebuilt['cool']['state_wire']) == dict(expected, schema=3)
    assert calls == before
    tampered = deepcopy(confirmed)
    tampered['rows'][0] = screen['rows'][0]
    with pytest.raises(ValueError, match='sealed evaluation request'):
        v6.publish(tampered, job=confirm_job)
    with pytest.raises(ValueError, match='Incomplete'):
        v6.prepare(revised, candidate, confirmed['memory'], ledger + selected[:-1], job=tmp_path / 'partial')
    with pytest.raises(ValueError, match='terminal'):
        v6.prepare(revised, candidate, screen['memory'], ledger + selected, job=tmp_path / 'leak')
    with pytest.raises(ValueError, match='Repeated, reordered'):
        v6.verified_learning_evidence(ledger + selected[::-1])
    with pytest.raises(ValueError, match='differs from its published'):
        v6.verified_learning_evidence(ledger + [dict(selected[0], committed=False), *selected[1:]])
    archive = v6.archive / 'episodes' / (selected[0]['episode_hash'] + '.json')
    archive.write_bytes(b'{}')
    with pytest.raises(ValueError, match='episode content hash'):
        v6.verified_learning_evidence(ledger + selected)


def test_boot_hook_rolls_back_even_before_first_family_commit(runtime, tmp_path):
    v6, calls = runtime
    path = tmp_path / 'one'
    tasks = [task('rollback'), task('first')]
    boot = v6.boot(SOURCE, tasks, [1, 2], job=path)
    rows = v6.publish(boot, job=path)
    assert rows[0]['status'] == 'deployed_learning_hook_failure'
    assert rows[0]['native_score'] is None and rows[0]['score'] is None and not rows[0]['committed']
    assert rows[0]['snapshot_before'] == rows[0]['snapshot_after'] == rows[1]['snapshot_before']
    assert v6.boot(SOURCE, tasks, [1, 2], job=path) == boot
    assert calls == ['rollback', 'first']
    assert json.loads(boot['memory']['cool']['state_wire']) == {'ids': ['first']}


def test_readonly_verification_binds_unselected_branch_and_detects_missing_receipt(runtime, tmp_path):
    v6, calls = runtime
    key = digest([SOURCE, {}])
    job = tmp_path / 'batch/jobs/screen' / key / 'private'
    tasks, seeds = [task('won'), task('lost')], [13, 21]
    branch = v6.evaluate(SOURCE, {}, tasks, seeds, stage='screen', job=job)
    expected = dict(job=job, stage='screen', tasks=tasks, seeds=seeds, source=SOURCE, memory={})
    ids = v6.verify_branch(branch, **expected)
    offline = dict(native_root=v6.native.root, fingerprint=v6.native.fingerprint, mechanism_key=key, **expected)
    assert verify_saved_branch(branch, **offline) == ids
    assert not v6.archive.exists()
    with pytest.raises(ValueError, match='tasks, order or seeds'):
        verify_saved_branch(branch, **dict(offline, seeds=seeds[::-1]))
    with pytest.raises(ValueError, match='different locked mechanism'):
        verify_saved_branch(branch, **dict(offline, mechanism_key='0' * 64))
    with pytest.raises(ValueError, match='different source'):
        verify_saved_branch(branch, **dict(offline, source=SOURCE + '\n'))
    assert len(set(ids)) == 2
    receipt = v6.native.root / 'episodes' / ids[1] / 'complete.json'
    receipt.unlink()
    with pytest.raises(FileNotFoundError):
        v6.verify_branch(branch, **expected)
    assert calls == ['won', 'lost']


def test_preloaded_replay_exercises_fresh_isolation_and_capability_suspension():
    from phase1_codegen.program import Program, WORKER
    from phase1_codegen.replay_worker import preload_replay_worker
    from tests.core.test_program_capabilities import FakeBroker, event_program

    program = Program(event_program('return {"answer": model_call("fake", {})}'))
    baseline_broker = FakeBroker('recorded fixture')
    baseline = program.run('event', {}, experience={}, capabilities=baseline_broker)
    with preload_replay_worker(WORKER):
        invalid = Program(event_program('return {"unused": missing}'))
        with pytest.raises(Rejected):
            invalid.run('event', {}, experience={})
        for _ in range(2):
            broker = FakeBroker('recorded fixture')
            actual = program.run('event', {}, experience={}, capabilities=broker)
            assert actual['value'] == baseline['value']
            assert actual['capability_calls'] == baseline['capability_calls']
            assert actual['worker_invocations'] == baseline['worker_invocations'] == 2
            for key in ('seccomp', 'no_new_privs', 'iterations_used', 'iteration_budget',
                        'cpu_seconds', 'address_space_bytes'):
                assert actual['isolation'][key] == baseline['isolation'][key]
            assert len(broker.calls) == 1


def test_replay_resume_restores_the_exact_completed_publication(runtime, tmp_path, monkeypatch):
    from rsi_paired import native as module

    v6, actor_calls = runtime
    boot_path, confirm_path = tmp_path/'boot-history', tmp_path/'confirm-history'
    boot = v6.boot(SOURCE, [task('booted')], [1], job=boot_path)
    ledger = v6.publish(boot, job=boot_path)
    confirm = v6.evaluate(SOURCE, boot['memory'], [task('lost'), task('won')], [2, 3],
                          job=confirm_path, stage='revalidation')
    ledger += v6.publish(confirm, job=confirm_path)
    source = SOURCE + '\n# same Hook semantics with a new source identity'
    baseline = v6.prepare(source, SOURCE, confirm['memory'], ledger, job=tmp_path/'uninterrupted')
    attempts = []
    replay = module.replay_episode

    def interrupt(bank, episode):
        attempts.append(episode['task_id'])
        if episode['task_id'] == 'lost':
            raise RuntimeError('synthetic replay interruption')
        return replay(bank, episode)

    job = tmp_path/'interrupted'
    monkeypatch.setattr(module, 'replay_episode', interrupt)
    with pytest.raises(RuntimeError, match='synthetic replay interruption'):
        v6.prepare(source, SOURCE, confirm['memory'], ledger, job=job)
    assert attempts == ['booted', 'lost']
    checkpoint = job/'replay-checkpoint.json'
    saved = json.loads(checkpoint.read_bytes())
    assert saved['progress']['completed'] == 1
    with pytest.raises(ValueError, match='registered candidate'):
        v6.prepare(source + '\n', SOURCE, confirm['memory'], ledger, job=job)

    def record(bank, episode):
        attempts.append(episode['task_id'])
        return replay(bank, episode)

    monkeypatch.setattr(module, 'replay_episode', record)
    assert v6.prepare(source, SOURCE, confirm['memory'], ledger, job=job) == baseline
    assert attempts == ['booted', 'lost', 'lost', 'won']
    timing = json.loads((job/'replay-timing.json').read_bytes())
    assert timing['resumed_from'] == 1 and timing['completed'] == 3
    assert timing['costs']['cool']['write_calls'] == 3
    assert actor_calls == ['booted', 'lost', 'won']

    saved['progress']['banks']['cool']['state_wire'] = '{}'
    checkpoint.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='registered candidate'):
        v6.prepare(source, SOURCE, confirm['memory'], ledger, job=job)


def test_family_lanes_merge_in_registered_order_and_publish_once(runtime, tmp_path):
    from concurrent.futures import Future

    v6, calls = runtime

    class LocalPool:
        def submit(self, function, source, memory, rows, job, phase, request_hash):
            result = Future()
            result.set_result(v6.run_lane(source, memory, rows, job, phase, request_hash))
            return result

    first = dict(task('cold-1'), family='cool')
    second = dict(task('hot-1'), family='heat')
    third = dict(task('cold-2'), family='cool')
    tasks, seeds = [first, second, third], [11, 12, 13]
    job = tmp_path/'parallel-branch'
    branch = v6.evaluate(SOURCE, {}, tasks, seeds, job=job, stage='revalidation', family_pool=LocalPool())
    assert calls == ['cold-1', 'cold-2', 'hot-1']
    assert [r['task_id'] for r in branch['rows']] == ['cold-1', 'hot-1', 'cold-2']
    v6.verify_branch(branch, job=job, source=SOURCE, memory={}, tasks=tasks, seeds=seeds, stage='revalidation')
    assert [r['task_id'] for r in v6.publish(branch, job=job)] == ['cold-1', 'hot-1', 'cold-2']
    assert json.loads(branch['memory']['cool']['state_wire'])['ids'] == ['cold-1', 'cold-2']
    assert json.loads(branch['memory']['heat']['state_wire'])['ids'] == ['hot-1']
    assert v6.evaluate(SOURCE, {}, tasks, seeds, job=job, stage='revalidation', family_pool=LocalPool()) == branch
    assert calls == ['cold-1', 'cold-2', 'hot-1']
