"""Ordered, bounded CPU replay of independent per-family memory transactions."""
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import Context
from copy import copy
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Lock
import time
from uuid import uuid4

from phase1_codegen.program import WORKER
from phase1_codegen.replay_worker import preload_replay_worker
from .workflow import _write


def configured_workers():
    value = os.environ.get('EVOMEMORY_REPLAY_WORKERS', '1')
    if value not in ('1', '2'):
        raise ValueError('EVOMEMORY_REPLAY_WORKERS must be 1 or 2')
    return int(value)


def eligible(source):
    """Only speculate for validated programs independent of RPCs and timing counters.

    A hook may copy its entire event or select a computed key. Require static field
    selection on the original event to rule out observation of budget_remaining
    through aliases, helper functions or iteration.
    """
    tree = ast.parse(source)
    if any(isinstance(n, ast.Name) and n.id == 'model_call' for n in ast.walk(tree)):
        return False
    entry = next(fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == 'on_event')
    parents = {child: node for node in ast.walk(entry) for child in ast.iter_child_nodes(node)}
    for node, parent in parents.items():
        if not isinstance(node, ast.Name) or node.id != 'event':
            continue
        if isinstance(parent, ast.Subscript) and parent.value is node:
            key = parent.slice
        elif isinstance(parent, ast.Attribute) and parent.attr == 'get' and parent.value is node:
            call = parents[parent]
            if not isinstance(call, ast.Call) or call.func is not parent or not call.args:
                return False
            key = call.args[0]
        else:
            return False
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str) or key.value == 'budget_remaining':
            return False
    return True


class _SharedTokenizer:
    """Fast tokenizers may borrow mutable configuration even when encoding a single string."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.lock = Lock()

    def count(self, value):
        with self.lock:
            return self.tokenizer.count(value)

    def clip(self, value, limit):
        with self.lock:
            return self.tokenizer.clip(value, limit)


@dataclass
class Row:
    row: dict
    family: str
    bank: object = None
    read_seconds: float = 0.
    replay_seconds: float = 0.
    replay_attempted: bool = False
    error: Exception = None


def _run(native, program, row, previous, replay, *, private):
    result = Row(row, row['family'])
    try:
        start = time.monotonic()
        episode = native._learning_episode(row)
        result.read_seconds = time.monotonic() - start
        result.family = episode['family']
        if previous is None:
            result.bank = native._bank(program, {}, result.family)
        elif private:
            # Another lane may fail earlier. The coordinator owns the old bank
            # until this row reaches its registered position.
            result.bank = native._bank(program, {result.family: previous.export_snapshot()}, result.family)
            result.bank.stats.update(previous.stats)
        else:
            result.bank = previous
        result.replay_attempted = True
        start = time.monotonic()
        try:
            replay(result.bank, episode)
        finally:
            result.replay_seconds = time.monotonic() - start
    except Exception as exc:
        result.error = exc
    return result


@contextmanager
def replay_rows(*, native, program, ledger, start, banks, boundaries, metrics_dir, workers, replay):
    """Yield results in ledger order. The caller advances the published bank and checkpoints."""
    if workers not in (1, 2):
        raise ValueError('Replay workers must be 1 or 2')
    if (workers == 1 or len({row['family'] for row in ledger[start:]}) < 2
            or not eligible(program.source)):
        yield (_run(native, program, row, banks.get(row['family']), replay, private=False)
               for row in ledger[start:])
        return

    # Each lane owns a trusted fork server outside the candidate sandbox. Each
    # event still receives its own restricted interpreter and resource limits.
    adapter = copy(native)
    adapter.tokenizer = _SharedTokenizer(native.tokenizer)
    path = Path(metrics_dir) / f'replay-parallel-attempt-{uuid4().hex}.json' if metrics_dir is not None else None
    receipt = dict(workers=2, status='started', start=start, submitted=0, delivered=0, max_in_flight=0,
                   discarded=[])
    if path is not None:
        _write(path, receipt)
    pending = deque()
    with ExitStack() as resources:
        available = deque()
        for _ in range(2):
            context = Context()
            scope = preload_replay_worker(WORKER)
            context.run(scope.__enter__)
            resources.callback(context.run, scope.__exit__, None, None, None)
            available.append(context)
        pool = resources.enter_context(ThreadPoolExecutor(max_workers=2))
        def results():
            cursor = start
            while cursor < len(ledger) or pending:
                while available and cursor < len(ledger):
                    row = ledger[cursor]
                    family = row['family']
                    if pending and (cursor in boundaries or any(item[1] == family for item in pending)):
                        break
                    lane = available.popleft()
                    previous = banks.get(family)
                    before = dict(previous.stats) if previous is not None else {}
                    future = pool.submit(lane.run, _run, adapter, program, row, previous, replay, private=True)
                    pending.append((cursor, family, lane, future, before))
                    receipt['submitted'] += 1
                    receipt['max_in_flight'] = max(receipt['max_in_flight'], len(pending))
                    cursor += 1
                index, family, lane, future, before = pending[0]
                result = future.result()
                pending.popleft()
                available.append(lane)
                receipt['delivered'] += 1
                yield result
            receipt['status'] = 'completed'

        try:
            yield results()
        finally:
            # A later row may have already consumed CPU when the earlier row
            # failed. Account for that physical work separately from the public
            # prefix used for candidate validity, repair and checkpoint costs.
            if receipt['status'] != 'completed':
                receipt['status'] = 'interrupted'
            for index, family, lane, future, before in pending:
                extra = dict(index=index, family=family, task_id=ledger[index]['task_id'], cancelled=future.cancel())
                if not extra['cancelled']:
                    result = future.result()
                    stats = result.bank.stats if result.bank is not None else {}
                    extra.update(read_seconds=result.read_seconds, replay_seconds=result.replay_seconds,
                                 error=str(result.error) if result.error is not None else None,
                                 cost_delta={key: value - before.get(key, 0) for key, value in stats.items()})
                    if result.error is not None:
                        extra['error_type'] = type(result.error).__name__
                        if hasattr(result.error, 'budget_violation'):
                            extra['budget_violation'] = result.error.budget_violation
                receipt['discarded'].append(extra)
            if path is not None:
                _write(path, receipt)
