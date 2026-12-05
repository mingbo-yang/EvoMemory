"""Budgeted candidate repairs using measured training storage failures before scoring."""
from .terminal_write import check_terminal_write, needs_terminal_history
from .workflow import ContractError, _read, _seed, canonical, digest


def storage_measurement(preparation, probe, *, extended=False):
    """Only expose qualification counters. Learning IDs, trajectories and test outcomes stay private."""
    if preparation and not preparation['ok']:
        stage = 'preparation'
        details = [preparation.get('budget_violation') or preparation.get('public_event_violation')]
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
        if detail['counter'] == 'public_event_type':
            if not extended:
                continue
            if (detail['event'] != 'task_end' or detail['field'] != 'experience.score'
                    or detail['public_type'] != 'null' or detail['operation'] not in ('<', '>', '<=', '>=', 'int', 'float')):
                raise ValueError('Invalid public terminal event violation')
            public.append({k: detail[k] for k in ('family', 'event', 'step', 'counter', 'field', 'public_type', 'operation')})
            continue
        if not (type(detail['used']) is int and type(detail['limit']) is int and detail['used'] > detail['limit']):
            raise ValueError('Invalid training budget measurement')
        public.append({k: detail[k] for k in ('family', 'event', 'step', 'counter', 'used', 'limit')})
    repairable = {'stored_tokens'}
    if extended:
        repairable.update(('model_call_prompt_characters', 'model_call_input_tokens', 'public_event_type'))
    storage = next((item for item in public if item['counter'] in repairable), None)
    if storage is None:
        return None
    result = dict(stage=stage, **storage)
    if len(public) > 1:
        result['violations'] = public
    return result


def repair_instruction(measurement):
    if measurement['counter'] == 'public_event_type':
        return ('The sandbox reported a numeric operation on None while handling a public terminal event with '
                'a nullable score. Support missing feedback without treating it as a measured zero. Preserve '
                'the assigned hypothesis and return the complete source. Training observation: ' + canonical(measurement))
    if measurement['counter'].startswith('model_call_'):
        return ('Correction of a measured auxiliary text model input overflow. Preserve the intent of the '
                'assigned hypothesis. Bound the full prompt including the query and retrieved history. '
                'Respect both the declared character limit and token limit on long inputs. Only the '
                'complete bounded prompt is sent to model_call. Return the complete source. '
                'Training measurement: ' + canonical(measurement))
    return ('Correction of a measured persistent-storage overflow before screening. '
            'Revise the supplied candidate to satisfy the limit while preserving its intended behavior. '
            'You may compact records, evict them, or request a permitted family capacity. '
            'Return the complete source. Training measurement: ' + canonical(measurement))


def qualification_measurement(root, key, *, extended=False):
    def outcome(stage):
        path = root / 'jobs' / stage / key / 'result.json'
        if path.is_file():
            row = _read(path)
            if digest(row['outcome']) != row['outcome_hash']:
                raise ValueError('Damaged qualification receipt: ' + str(path))
            return row['outcome']
    return storage_measurement(outcome('preparation'), outcome('preflight'), extended=extended)


BRANCH_REPAIR_RULE = 'branch_source_v1'


def correction_key(slot, source_hash, branch_scoped):
    return f'{slot[0]}-{source_hash}' if branch_scoped and slot[0] in ('O', 'N') else source_hash


def correction_owners(slots, seed, *, branch_scoped=False):
    """Choose a representative per repair key under the registered rule."""
    if branch_scoped:
        owners = {}
        candidates = ((name, row) for name, row in slots.items()
                      if name not in ('parent', 'retained') and row.get('source_hash') is not None)
        # A mixed group shares one paid correction stream. Satisfying the stricter
        # declaration admits either alias; which slot was listed first is immaterial.
        for name, row in sorted(candidates, key=lambda item: (
                not needs_terminal_history(item[1].get('hypothesis', {})), item[0])):
            owners.setdefault(correction_key(name, row['source_hash'], True), name)
        return owners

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


def repair_binding(slot, mother_hash, index, previous, error, *, paired_seed=None):
    if paired_seed is None:
        seed = _seed(slot['seed'], 'storage-repair', index)
    else:
        # Match resource draws even if the same source occupied different slots
        # or the two branches spent different amounts on syntax correction.
        seed = _seed(paired_seed, 'paired-storage-repair', slot['source_hash'], index - slot['syntax_repairs'])
    return dict(owner=slot['slot'], original=slot['source_hash'], mother=mother_hash,
                evolver=slot['requested_evolver_hash'], packet=slot['proposal_context_hash'],
                hypothesis=slot['hypothesis'], index=index, seed=seed,
                previous=digest(previous), error=error)


def correction_loop(owner, facts, aliases, mother_hash, used_sources, generate, check, qualify, *,
                    paired_seed=None, packet=None, other_aliases=(), qualify_other_aliases=None):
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
        binding = repair_binding(owner, mother_hash, index, previous, error, paired_seed=paired_seed)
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
        try:
            check_terminal_write(source, owner['hypothesis'], packet or {})
        except ContractError as exc:
            error = str(exc)
            attempt.update(status='terminal_write_contract', check_error=error)
            if other_aliases and 'alias_replacement' not in receipt:
                # The same paid draft can still implement the other slots' declarations.
                passed, reason, measurement = qualify_other_aliases(source)
                attempt['alias_qualification'] = dict(valid=passed, error=reason, failure=measurement)
                if passed:
                    receipt['alias_replacement'] = dict(source_hash=output, aliases=list(other_aliases))
            continue
        passed, reason, measurement = qualify(source)
        effective = source
        receipt['replacement'] = output
        if passed:
            receipt.pop('alias_replacement', None)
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
    extended = getattr(batch.api, 'implementation_version', None) == 'evomemory-v6.2'
    branch_scoped = batch.branch_storage_repair
    sources = records.copy()
    owners = correction_owners(sources, batch.seed, branch_scoped=branch_scoped)
    for name, key in [(name, row['source_hash']) for name, row in sources.items()
                      if not row['valid'] and row.get('rejection_stage') and name not in ('parent', 'retained')]:
        identity = correction_key(name, key, branch_scoped)
        used = set() if branch_scoped else batch.repaired_storage_sources
        if key in used or name != owners[identity]:
            continue
        facts = qualification_measurement(batch.j.root, key, extended=extended)
        if facts is None:
            continue
        policy, packet = batch.group_inputs[name[0]]
        candidates = sources if branch_scoped else records
        owner = candidates[name]
        aliases = [n for n, r in candidates.items() if n.startswith(name[0]) and r.get('source_hash') == key]
        originals = {n: candidates[n] for n in aliases}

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
            return batch.j.job(f"storage_repairs/{identity}/{binding['index']}", binding, call)['source']

        def check(index, source):
            batch.j.job(f'storage_checks/{identity}/{index}', [digest(source), batch.mother_hash],
                        lambda: batch.api.check(source))

        def requalify(source, slots, target):
            changed = {n: dict(originals[n], source=source, source_hash=digest(source), valid=True, error=None)
                       for n in slots}
            for row in changed.values():
                row.pop('rejection_stage')
                row.pop('success_count')
            qualify(changed)
            target.update(changed)
            row = changed[slots[0]]
            failure = qualification_measurement(batch.j.root, row['source_hash'], extended=extended) if not row['valid'] else None
            return row['valid'], row.get('error'), failure

        other_aliases = [n for n in aliases if not needs_terminal_history(originals[n]['hypothesis'])]
        fallback = {}
        receipt, _ = correction_loop(owner, facts, aliases, batch.mother_hash, used, generate, check,
                                     lambda source: requalify(source, aliases, records),
                                     paired_seed=batch.seed if branch_scoped and phase == 'meta' else None,
                                     packet=packet, other_aliases=other_aliases,
                                     qualify_other_aliases=lambda source: requalify(source, other_aliases, fallback))
        if receipt.get('alias_replacement'):
            records.update(fallback)
        receipts[identity] = receipt
        for n in aliases:
            records[n]['resource_repair'] = receipt
    batch.j.seal('resource_repairs/' + phase, receipts)
