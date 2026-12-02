"""Bound round-end reflection outputs without reopening the native comparison."""
from copy import deepcopy

from evomem.common import events

from .v5_roles import validate_reflection
from .workflow import ContractError, InfrastructurePending, _read, digest


def _returned_outputs(journal, role, failures):
    """Bind each invalid model output to its physical response and billed attempts, including older v6 jobs."""
    root = journal.adapter.root
    costs = {}
    for event in events(root / 'role_costs.jsonl'):
        if event['role'] == role + '_reflect':
            costs.setdefault(event['request_key'], []).append(event)
    wires = {}
    for key, entries in costs.items():
        if not any(row['status'] == 'received' for row in entries):
            continue
        folder = root / 'requests' / key
        intents = sorted(folder.glob('intent*.json'))
        if not intents:
            raise InfrastructurePending('Missing reflection request intent for ' + key)
        intent = _read(intents[0])
        binding = {k: intent[k] for k in ('role', 'model_fingerprint', 'request', 'policy_hash')}
        for job, error in failures:
            path = (journal.root / 'jobs' / job / 'private').relative_to(root.parent).as_posix()
            if digest(dict(binding, job=path)) == key:
                if job in wires:
                    raise ValueError('Multiple distinct received requests for one reflection output')
                raw = folder / 'response.json'
                wires[job] = dict(job=job, error=error, request_key=key, raw_response=raw.relative_to(root.parent).as_posix(),
                                  response_hash=digest(_read(raw)), costs=entries)
    if len(wires) != len(failures):
        raise InfrastructurePending('Cannot bind a reflection failure to a returned output and its cost')
    return [wires[job] for job, _ in failures]


def collect_round_reflections(journal, components, policies, facts, reasons):
    results = {}
    for role in components if facts is not None else ():
        prefix = f'duplicate_reflections/round_end/{role}'
        policy = policies[role]
        previous = None
        failures = []
        # Reuse all slots opened by an older version, including a pending transport
        # attempt. A fresh round has only output 0 and its single correction 1.
        directory = journal.root / 'jobs' / prefix
        existing = {int(p.parent.name) for p in directory.glob('*/attempt-*.json')}
        if existing != set(range(len(existing))):
            raise ValueError('Noncontiguous reflection attempt history')
        for index in range(max(2, len(existing))):
            job = f'{prefix}/{index}'
            def perform():
                value = journal.adapter.reflect_duplicate(role, deepcopy(policy), deepcopy(facts), previous)
                return validate_reflection(value, facts)
            try:
                value = journal.job(job, [digest(policy), digest(facts), previous], perform)
            except ContractError as exc:
                previous = str(exc)
                failures.append((job, previous))
                continue
            results[role] = dict(job=job, policy_hash=digest(policy), response=value)
            break
        else:
            results[role] = dict(status='reflection_invalid', policy_hash=digest(policy),
                                 attempts=_returned_outputs(journal, role, failures))
    receipt = dict(reasons=reasons, facts_hash=digest(facts), roles=results)
    if any(row.get('status') == 'reflection_invalid' for row in results.values()):
        receipt['status'] = 'reflection_invalid'
    journal.seal('duplicate_reflections/round_end', receipt)
    return receipt
