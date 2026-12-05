"""Prepare one immutable memory per source and probe a private copy for hard limits."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from phase1_codegen.alfworld_goal import AlfworldGoalError
from phase1_codegen.hooks import HookSession, public_terminal_experience
from phase1_codegen.policy import GeneratedBudgetExceeded, Rejected
from phase1_codegen.program import Program, WorkerStartupError
from .workflow import ContractError, _write, digest


def pressure_samples(ledger):
    """Rank visible learning trials by event count, with registered order breaking ties."""
    families = defaultdict(list)
    for row in ledger:
        if row['phase'] != 'learning':
            raise ValueError('Pressure fixtures require registered learning episodes')
        families[row['family']].append(row)
    for family, rows in sorted(families.items()):
        ranked = sorted(rows, key=lambda r: -r.get('evidence', {}).get('events', 0))
        # Small engineering panels may only have one visible learning task per family.
        yield family, [ranked[i % len(ranked)] for i in range(3)]


def _run_sample(bank, episode, task_id):
    """Exercise archived external stimuli with a new synthetic ID; never import a native score."""
    session = HookSession(bank, {'id': task_id, 'family': episode['family'], 'environment': episode['environment']},
                          allow_write=True)
    events = episode['memory_hook']['events']
    if (len(events) < 2 or events[0]['event']['type'] != 'task_start'
            or events[-1]['event']['type'] != 'task_end' or any(row['status'] != 'valid' for row in events)):
        raise ValueError('Pressure fixture requires a complete verified learning event stream')
    terminal = public_terminal_experience(episode)
    if digest(terminal) != digest(events[-1]['event']['experience']):
        raise ValueError('Pressure fixture has inconsistent terminal evidence')
    terminal['task_id'] = task_id
    started = monotonic()
    try:
        for index, item in enumerate(events):
            event = item['event']
            kind = event['type']
            if kind == 'task_end':
                if index != len(events) - 1:
                    raise ValueError('Pressure fixture has a nonterminal task_end')
                session.finish(terminal)
            else:
                session.emit(kind, {k: v for k, v in event.items() if k not in ('type', 'session')})
        session.publish()
        result = {'status': 'passed'}
    except (WorkerStartupError, AlfworldGoalError):
        raise
    except Rejected as exc:
        last = session.trace[-1] if session.trace else {}
        violation = last.get('budget_violation')
        if isinstance(exc, GeneratedBudgetExceeded) and violation:
            result = dict(status='over_budget', **violation)
        elif hasattr(exc, 'public_event_violation'):
            result = dict(status='public_event_type_error', **exc.public_event_violation)
        else:
            # Only trusted evidence is eligible for a scored-free qualification repair.
            result = {'status': 'inconclusive'}
        result.update(event=kind, position=index, step=event.get('step'), error=str(exc))
        session.abort(str(exc))
    result.update(elapsed_seconds=monotonic() - started, events=index + 1,
                  usage=dict(session.usage), task_id=task_id)
    return result


def pressure_test(native, source, prepared, ledger):
    """Use disposable family banks; synthetic writes never enter formal snapshots or the ledger."""
    started = monotonic()
    report = dict(version='v5-training-pressure-1', engineering_only=True,
                  source=digest(source), snapshot_hashes={f: s['snapshot_hash'] for f, s in prepared.items()},
                  samples=[], status='passed')
    from .panel import STORAGE_EVOLUTION_PROTOCOLS
    collect_families = getattr(native, 'protocol', None) in STORAGE_EVOLUTION_PROTOCOLS
    if collect_families:
        report['violations'] = []
    program = Program(source)
    known = {r['task_id'] for r in ledger}
    for family, rows in pressure_samples(ledger):
        bank = native._bank(program, prepared, family)
        for index, row in enumerate(rows):
            task_id = 'rsi-' + getattr(native, 'environment', 'alfworld') + '/' + digest(['v5-pressure', family, row['episode_hash'], index])[:18]
            if task_id in known:
                raise ValueError('Pressure task ID collision')
            known.add(task_id)
            outcome = _run_sample(bank, native._learning_episode(row), task_id)
            outcome.update(family=family, source_episode_hash=row['episode_hash'])
            report['samples'].append(outcome)
            extended_counter = outcome.get('counter') in ('public_event_type', 'model_call_prompt_characters',
                                                          'model_call_input_tokens')
            if extended_counter and getattr(native, 'implementation_version', None) != 'evomemory-v6.2':
                outcome['status'] = 'inconclusive'
            if outcome['status'] in ('over_budget', 'public_event_type_error'):
                report['status'] = 'rejected'
                report.setdefault('first_violation', outcome)
                if collect_families:
                    report['violations'].append(outcome)
                    break
                report['elapsed_seconds'] = monotonic() - started
                return report
            if outcome['status'] == 'inconclusive' and report['status'] != 'rejected':
                report['status'] = 'inconclusive'
    report['elapsed_seconds'] = monotonic() - started
    return report


def run_stage(native, stage, job_path, args):
    if stage == 'preparation':
        return native.prepare(*args, metrics_dir=job_path)
    if stage == 'preflight':
        return pressure_test(native, *args)
    raise ValueError('Unknown preparation stage')


def prepare_unique(adapter, journal, prepared, records, original, mother_hash, memory, ledger):
    """Run journaled work per exact source before dispatching native evaluation panels."""
    prepared[digest(original)] = memory
    sources = {digest(row['source']): row['source'] for row in records.values() if row['valid']}
    missing = [(key, source) for key, source in sources.items() if key not in prepared]
    if not missing:
        return
    def prepare_one(item):
        key, source = item
        try:
            bank = journal.job('preparation/' + key, [mother_hash, key],
                               lambda path: adapter.prepare_isolated(
                                   'preparation', path, (source, original, memory, ledger)), isolated=True)
        except ContractError as error:
            return key, None, str(error), 'preparation'
        probe = journal.job('preflight/' + key, [mother_hash, key, digest(bank), 'v5-training-pressure-1'],
                            lambda path: adapter.prepare_isolated(
                                'preflight', path, (source, bank, ledger)), isolated=True)
        if probe['status'] == 'rejected':
            violation = probe['first_violation']
            if violation['counter'] == 'public_event_type':
                return key, None, 'Public terminal event produced a numeric TypeError on None', 'preflight'
            reason = (f"Training pressure exceeded {violation['counter']}: "
                      f"{violation['used']} > {violation['limit']} at "
                      f"{violation['family']}/{violation['event']}/{violation['step']}")
            return key, None, reason, 'preflight'
        return key, bank, None, None

    workers = min(4, adapter.candidate_workers, len(missing))
    started = monotonic()
    if workers == 1:
        outcomes = [prepare_one(item) for item in missing]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(prepare_one, missing))
    for key, bank, error, stage in outcomes:
        if error is None:
            prepared[key] = bank
        else:
            for row in records.values():
                if row['valid'] and digest(row['source']) == key:
                    row.update(valid=False, success_count=None, error=error, rejection_stage=stage)
    # Each group has its own timing. A resumed run preserves the first completed group's metric.
    timing_path = journal.root / 'preparation-timings' / (digest(list(sources)) + '.json')
    if not timing_path.exists():
        _write(timing_path, dict(workers=workers, sources=[k for k, _ in missing],
                                 elapsed_seconds=monotonic()-started))
