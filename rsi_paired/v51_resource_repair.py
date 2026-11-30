"""Budgeted candidate repairs using measured training storage failures before scoring."""
from .workflow import ContractError, _read, _seed, canonical, digest


def storage_measurement(preparation, probe):
    """Only expose qualification counters. Learning IDs, trajectories and test outcomes stay private."""
    if preparation and not preparation['ok']:
        stage = 'preparation'
        details = [preparation.get('budget_violation')]
    elif probe and probe['ok'] and probe['value']['status'] == 'rejected':
        stage = 'preflight'
        report = probe['value']
        details = report.get('violations', [report['first_violation']])
    else:
        return None
    public = []
    for detail in details:
        if not detail:
            continue
        if not (type(detail['used']) is int and type(detail['limit']) is int and detail['used'] > detail['limit']):
            raise ValueError('Invalid training budget measurement')
        public.append({k: detail[k] for k in ('family', 'event', 'step', 'counter', 'used', 'limit')})
    storage = next((item for item in public if item['counter'] == 'stored_tokens'), None)
    if storage is None:
        return None
    result = dict(stage=stage, **storage)
    if len(public) > 1:
        result['violations'] = public
    return result


def repair_instruction(measurement):
    return ('Correction of a measured persistent-storage overflow before screening. '
            'Revise the supplied candidate to satisfy the limit while preserving its intended behavior. '
            'You may compact records, evict them, or request a permitted family capacity. '
            'Return the complete source. Training measurement: ' + canonical(measurement))


def qualification_measurement(root, key):
    def outcome(stage):
        path = root / 'jobs' / stage / key / 'result.json'
        if path.is_file():
            row = _read(path)
            if digest(row['outcome']) != row['outcome_hash']:
                raise ValueError('Damaged qualification receipt: ' + str(path))
            return row['outcome']
    return storage_measurement(outcome('preparation'), outcome('preflight'))


def correction_owners(slots, seed):
    """A duplicate in both optimizer branches receives one seeded author, independent of slot count."""
    branches = {}
    for name, row in slots.items():
        if name in ('parent', 'retained') or row.get('source_hash') is None:
            continue
        representatives = branches.setdefault(row['source_hash'], {})
        prefix = name[0]
        representatives[prefix] = min(name, representatives.get(prefix, name))
    owners = {}
    for key, representatives in branches.items():
        labels = sorted(representatives)
        owner = labels[_seed(seed, 'storage_repair_owner', key) % len(labels)]
        owners[key] = representatives[owner]
    return owners


def repair_binding(slot, mother_hash, index, previous, error):
    return dict(owner=slot['slot'], original=slot['source_hash'], mother=mother_hash,
                evolver=slot['requested_evolver_hash'], packet=slot['proposal_context_hash'],
                hypothesis=slot['hypothesis'], index=index, seed=_seed(slot['seed'], 'storage-repair', index),
                previous=digest(previous), error=error)


def correction_loop(owner, facts, aliases, mother_hash, used_sources, generate, check, qualify):
    """Reconstruct the budget from original syntax draws and each subsequent generated draft.

    Callbacks either execute journaled operations or read and validate their saved receipts.
    Only a checked source can reach qualification. The last qualified input, even when it
    overflowed, is the exact source used by the downstream score/rejection record.
    """
    from .panel import V51_REPAIR_LIMIT

    key = owner['source_hash']
    spent = owner['syntax_repairs']
    receipt = dict(owner=owner['slot'], aliases=aliases, original=key, failure=facts, attempts=[],
                   generation='budget_exhausted', replacement=None, syntax_repairs_before=spent,
                   repair_limit=V51_REPAIR_LIMIT, repair_draws_used=spent)
    previous, error = owner['source'], repair_instruction(facts)
    seen = {key}
    used_sources.add(key)
    effective = None
    for index in range(spent + 1, V51_REPAIR_LIMIT + 1):
        binding = repair_binding(owner, mother_hash, index, previous, error)
        attempt = dict(index=index, input_source_hash=digest(previous), error=error, output_source_hash=None)
        receipt['attempts'].append(attempt)
        receipt['repair_draws_used'] = index
        try:
            source = generate(binding, previous, error)
        except ContractError as exc:
            error = str(exc)
            attempt.update(status='format_error', check_error=error)
            previous = exc.draft
            if error.startswith('Previous draft and its provenance do not fit'):
                receipt['generation'] = 'context_exhausted'
                break
            continue
        output = digest(source)
        attempt['output_source_hash'] = output
        if output in seen or output in used_sources:
            attempt['status'] = receipt['generation'] = 'repeated_source'
            break
        seen.add(output)
        previous = source
        try:
            check(index, source)
        except ContractError as exc:
            error = str(exc)
            attempt.update(status='syntax_error', check_error=error)
            continue
        passed, reason, measurement = qualify(source)
        effective = source
        receipt['replacement'] = output
        if passed:
            receipt.pop('replacement_failure', None)
            receipt.pop('replacement_error', None)
            attempt['status'] = receipt['generation'] = 'corrected'
            break
        receipt.update(replacement_failure=measurement, replacement_error=reason)
        attempt.update(status='qualification_rejected', failure=measurement, check_error=reason)
        if measurement is None:
            receipt['generation'] = 'qualification_rejected'
            break
        used_sources.add(output)
        error = repair_instruction(measurement)
    return receipt, effective


def repair_storage_candidates(batch, records, phase, qualify):
    """Resolve the registered slots before dispatching this panel, preserving original sealed drafts."""
    receipts = {}
    owners = correction_owners(records, batch.seed)
    for name, key in [(name, row['source_hash']) for name, row in records.items()
                      if not row['valid'] and row.get('rejection_stage') and name not in ('parent', 'retained')]:
        if key in batch.repaired_storage_sources or name != owners[key]:
            continue
        facts = qualification_measurement(batch.j.root, key)
        if facts is None:
            continue
        owner = records[name]
        policy, packet = batch.group_inputs[name[0]]
        aliases = [n for n, r in records.items() if n.startswith(name[0]) and r.get('source_hash') == key]
        originals = {n: records[n] for n in aliases}

        def generate(binding, previous, error):
            def call():
                response = batch.api.propose_hypothesis(policy, batch.original, packet, binding['seed'], previous,
                                                       error, owner['slot_index'] - 1, owner['hypothesis'])
                if (response.get('loaded_evolver_hash') != binding['evolver']
                        or response.get('public_hash') != binding['packet']):
                    raise ValueError('Storage repair used a different Evolver or evidence')
                if not isinstance(response.get('source'), str) or not response['source'].strip():
                    raise ContractError('Storage repair requires complete source')
                return response
            return batch.j.job(f"storage_repairs/{key}/{binding['index']}", binding, call)['source']

        def check(index, source):
            batch.j.job(f'storage_checks/{key}/{index}', [digest(source), batch.mother_hash],
                        lambda: batch.api.check(source))

        def requalify(source):
            changed = {n: dict(row, source=source, source_hash=digest(source), valid=True, error=None)
                       for n,row in originals.items()}
            for row in changed.values():
                row.pop('rejection_stage')
                row.pop('success_count')
            qualify(changed)
            records.update(changed)
            row = changed[name]
            failure = qualification_measurement(batch.j.root, row['source_hash']) if not row['valid'] else None
            return row['valid'], row.get('error'), failure

        receipt, _ = correction_loop(owner, facts, aliases, batch.mother_hash, batch.repaired_storage_sources,
                                     generate, check, requalify)
        receipts[key] = receipt
        for n in aliases:
            records[n]['resource_repair'] = receipt
    batch.j.seal('resource_repairs/' + phase, receipts)
