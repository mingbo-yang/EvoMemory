"""Reconstruct variable group submissions independently from their saved journal and wire."""
from .coevolution_audit import _wire
from .v5_inquiry import exploration_view, reconsideration
from .roles import _draft_excerpt, proposal_source
from .terminal_write import needs_terminal_history, null_score_contract
from .v5_groups import candidate_repair_limit, source_groups
from .v5_roles import checked_plan
from .workflow import _draft_seed, _read, _seed, digest


def _verify_send(audit, job, role, outcome, policy, packet, source, previous, error, seed, row=None):
    if not audit.real:
        return
    # A locally over-budget draft can consume a repair without a physical send.
    if not outcome['ok'] and outcome['error'].startswith('Previous draft and its provenance do not fit'):
        return
    wire = _wire(audit, job, role, outcome, seed=seed)
    if not wire:
        return
    body, decoded, actual_policy = wire
    runtime = _read(audit.root / 'runtime.json')
    view = exploration_view(packet) if role == 'plan_group' and 'explore' in runtime.get('inquiry_mode', ()) else packet
    audit.check(body['public_evidence'] == view and body['current_source'] == source
                and actual_policy == policy, f'Changed public proposal evidence or policy: {job}')
    shown = body.get('own_draft')
    if isinstance(shown, dict) and isinstance(previous, str):
        size = len(shown.get('prefix', '')) + len(shown.get('suffix', ''))
        audit.check(0 < size < len(previous) and shown == _draft_excerpt(previous, size),
                    f'Unbound repair excerpt: {job}')
    else:
        audit.check(shown == previous, f'Unbound repair input: {job}')
    audit.check(body.get('own_contract_error') == error, f'Unbound repair reason: {job}')
    if row is not None:
        audit.check(body['assigned_hypothesis'] == row['hypothesis']
                    and body.get('duplicate_replacement') == row['duplicate']
                    and body['proposal_slot'] == {'index': row['slot_index'], 'count': 3},
                    f'Wrong assigned proposal: {job}')
    if role == 'plan_group' and not outcome['ok'] and outcome['error'].startswith('Reconsider the supported observation'):
        checked = checked_plan(decoded, packet['evidence_ids'], require_experience_source=bool(null_score_contract(view)))
        audit.check(not error and outcome['error'] == reconsideration(packet, checked)
                    and outcome.get('draft') == checked['retain_reason'],
                    f'Unbound inquiry reconsideration: {job}')
    if outcome['ok']:
        value = outcome['value']
        actual = (checked_plan(decoded, view['evidence_ids'], require_experience_source=bool(null_score_contract(view)))
                  if role == 'plan_group' else {'source': proposal_source(decoded)})
        audit.check(value == dict(actual, loaded_evolver_hash=policy, public_hash=digest(packet)),
                    f'Proposal result differs from raw model response: {job}')


def _slot(audit, prefix, row, run, initial_spend, plan, policy, packet, mother, reg):
    name = row['slot']
    index = int(name[1:]) - 1
    seed = _seed(reg['seed'], 'primary' if prefix == 'P' else 'paired', index)
    audit.check(row['slot_index'] == index+1 and row['parent_snapshot_hash'] == digest(mother)
                and row['source_memory_hash'] == digest(mother['memory'])
                and row['learning_cutoff'] == mother['learning_cutoff']
                and row['parent_framework_hash'] == digest(mother['framework'])
                and row['requested_evolver_hash'] == policy and row['loaded_evolver_hash'] == policy
                and row['proposal_context_hash'] == digest(packet) and row['seed'] == seed,
                f'Unbound v5 candidate: {name}')
    previous = error = source = None
    base = seed if run == 'initial' else _seed(seed, 'duplicate_retry')
    binding = {k: row[k] for k in ('slot','phase','slot_index','seed','parent_snapshot_hash','source_memory_hash',
                                    'learning_cutoff','parent_framework_hash','requested_evolver_hash',
                                    'proposal_context_hash','hypothesis','duplicate')}
    for n, draft in enumerate(row['drafts']):
        draw = _draft_seed(base, initial_spend+n)
        job = f'proposals/{name}/{run}/{n}'
        audit._job_binding(job, dict(binding, draft=n, draft_seed=draw, previous_hash=digest(previous), error=error))
        out = audit.outcome(job)
        if not audit.check(bool(out), f'Missing v5 proposal job: {job}'):
            return
        if run == 'initial' and index == n == 0:
            audit.check(out['ok'] and out['value'] == dict(source=plan['source'], from_plan=prefix,
                        loaded_evolver_hash=policy, public_hash=digest(packet)), 'First source differs from its plan')
        else:
            _verify_send(audit, job, 'propose', out, policy, packet, mother['framework'], previous, error, draw, row)
        if out['ok']:
            previous = out['value']['source']
            ck = f'checks/{name}/{run}/{n}'
            audit._job_binding(ck, [digest(previous),digest(mother)])
            verdict = audit.outcome(ck)
            audit.check(bool(verdict), f'Missing syntax check: {ck}')
            error = None if verdict['ok'] else verdict['error']
            if error is None:
                source = previous
                audit.check(n+1 == len(row['drafts']), f'Unexpected retry after success: {name}')
        else:
            previous, error = out.get('draft'), out['error']
        audit.check(draft == dict(index=n, seed=draw, source=previous, error=error), f'Wrong draft: {job}')
    spent = initial_spend + len(row['drafts']) - 1
    audit.check(row['drafts'] and spent == row['syntax_repairs'] and spent <= candidate_repair_limit(reg['protocol'])
                and row['valid'] == (source is not None) and row['error'] == error and row['source'] == source
                and row['source_hash'] == (digest(source) if source is not None else None), f'Invalid slot: {name}')


def verify_group(audit, prefix, policy, packet, mother, reg):
    summary = audit.load(f'groups/{prefix}/summary.json')
    if summary is None:
        return
    name = 'primary' if prefix == 'P' else 'paired'
    base = _seed(reg['seed'], name, 0)
    previous = error = plan = None
    limit = candidate_repair_limit(reg['protocol'])
    for i in range(limit + 1):
        job = f'plans/{prefix}/{i}'
        seed = _draft_seed(base, i)
        audit._job_binding(job, [policy, digest(packet), digest(mother), seed, digest(previous),error])
        out = audit.outcome(job)
        if not audit.check(bool(out), f'Missing group plan: {job}'):
            return
        _verify_send(audit, job, 'plan_group', out, policy, packet, mother['framework'], previous, error, seed)
        if out['ok']:
            plan = out['value']
            break
        previous, error = out.get('draft'), out['error']
    hypotheses = plan['hypotheses'] if plan else []
    errors = i if plan else limit + 1
    status = 'invalid_plan' if plan is None else 'submitted' if hypotheses else 'retained'
    audit.check(summary['hypotheses'] == hypotheses and summary['status'] == status and summary['plan_errors'] == errors
                and summary['retain_reason'] == (plan['retain_reason'] if plan else None), f'Wrong group contract: {prefix}')
    initial = audit.load(f'groups/{prefix}/initial.json')
    names = [prefix+str(i+1) for i in range(len(hypotheses))]
    audit.check(set(initial) == set(names) and len(names) <= 3, f'Unplanned hypotheses: {prefix}')
    final = {k: audit.load(f'slots/{k}.json') for k in names}
    audit.check(summary['initial'] == source_groups(initial, mother['framework'])
                and summary['final'] == source_groups(final, mother['framework']), f'Wrong duplicate counts: {prefix}')
    retry = summary['retry']
    collisions = set(summary['initial']['parent_copies']) | set(summary['initial']['sibling_copies'])
    alternate = plan.get('alternative') if plan else None
    expected_retry = next((s for s in names if s in collisions), None) if alternate and alternate not in hypotheses else None
    audit.check((retry['slot'] if retry else None) == expected_retry, f'Wrong duplicate retry: {prefix}')
    for i, slot in enumerate(names):
        row = initial[slot]
        audit.check(row['hypothesis'] == hypotheses[i] and row['duplicate'] is None, f'Changed hypothesis: {slot}')
        _slot(audit, prefix, row, 'initial', errors if i == 0 else 0, plan, policy, packet, mother, reg)
        last = final[slot]
        if retry and slot == retry['slot']:
            expected = dict(slot=slot, duplicate_of=summary['initial']['sibling_copies'].get(slot,'parent'),
                            source_hash=row['source_hash'])
            duplicate = last['source'] is not None and (last['source'] == mother['framework']
                        or any(v['source'] == last['source'] for k,v in final.items() if k != slot))
            audit.check(last['duplicate'] == expected and last['hypothesis'] == alternate
                        and retry == dict(expected,hypothesis=alternate,still_duplicate=duplicate),
                        f'Wrong alternate: {slot}')
            _slot(audit, prefix, last, 'alternate', row['syntax_repairs'], plan, policy, packet, mother, reg)
        else:
            audit.check(last == row, f'Unexpected replacement: {slot}')
        audit.slots[slot] = dict(seed=last['seed'], valid=last['valid'], syntax_repairs=last['syntax_repairs'])


def verify_resource_repairs(audit, phase, names, mother, records, seed):
    """Derive each effective source from the submitted slot, measured failure and signed correction."""
    from .v51_resource_repair import correction_key, correction_owners, correction_loop, storage_measurement
    from .workflow import ContractError

    slots = {name: audit.load(f'slots/{name}.json') for name in names}
    sources = {n: row['source'] for n, row in slots.items() if row is not None}
    sealed = audit.load(f'resource_repairs/{phase}.json')
    if sealed is None:
        audit.check(records is None, f'Missing {phase} resource correction seal')
        return sources
    branch_scoped = audit.branch_storage_repair
    owners = correction_owners(slots, seed, branch_scoped=branch_scoped)
    prior = {}
    if phase == 'meta' and not branch_scoped:
        prior = audit.load('resource_repairs/primary.json', {})
    used = set(prior)
    for prior_receipt in prior.values():
        used.update(a['output_source_hash'] for a in prior_receipt['attempts'] if a.get('failure'))
    expected = {}
    for name in names:
        row = slots[name]
        if not row['valid']:
            continue
        key = row['source_hash']
        identity = correction_key(name, key, branch_scoped)
        sources_used = set() if branch_scoped else used
        if key in sources_used or name != owners[identity] or row['source'] == mother['framework']:
            continue
        prep_job = 'preparation/' + key
        probe_job = 'preflight/' + key
        prepared = audit.outcome(prep_job)
        probe = audit.outcome(probe_job)
        facts = storage_measurement(prepared, probe)
        if facts is None:
            continue
        audit._job_binding(prep_job, [digest(mother), key])
        if audit.real:
            from phase1_codegen.storage_budget import family_capacity
            for measurement in facts.get('violations', [facts]):
                if measurement['counter'] == 'stored_tokens':
                    audit.check(measurement['limit'] == family_capacity(row['source'], measurement['family']),
                                f'Overflow limit differs from candidate capacity: {name}')
            if prepared['ok']:
                for family, snapshot in prepared['value'].items():
                    audit._check_storage(row['source'], family, snapshot)
                report = probe['value']
                failed = [sample for sample in report['samples'] if sample['status'] == 'over_budget']
                audit.check(bool(failed) and report['first_violation'] == failed[0] and report['violations'] == failed and
                            len({v['family'] for v in failed}) == len(failed) and
                            {v['family'] for v in report['samples']} == set(prepared['value']) and
                            report['snapshot_hashes'] == {f:s['snapshot_hash'] for f,s in prepared['value'].items()},
                            f'Pressure failure differs from prepared snapshots or measured sample: {name}')
            else:
                sidecar = audit.load('jobs/' + prep_job + '/private/replay-rejection.json')
                audit.check(sidecar is not None and all(sidecar.get(k) == v
                            for k,v in prepared['budget_violation'].items()), f'Unbound replay error: {name}')
        if prepared['ok']:
            audit._job_binding(probe_job, [digest(mother), key, digest(prepared['value']), 'v5-training-pressure-1'])
            audit.check(probe['value'].get('source', key) == key, 'Wrong original preflight source')
        packet_file = {'P': 'H_pre.json', 'O': 'H_meta_old.json', 'N': 'H_meta_new.json'}[name[0]]
        packet = audit.load(packet_file)
        def generate(binding, previous, error):
            job = f"storage_repairs/{identity}/{binding['index']}"
            audit._job_binding(job, binding)
            reply = audit.outcome(job)
            if reply is None:
                raise ValueError(f'Missing measured storage correction: {job}')
            _verify_send(audit, job, 'propose', reply, binding['evolver'], packet, mother['framework'],
                         previous, error, binding['seed'], dict(row, duplicate=None))
            if not reply['ok']:
                raise ContractError(reply['error'], draft=reply.get('draft'))
            result = reply['value']
            audit.check(result['loaded_evolver_hash'] == binding['evolver'] and result['public_hash'] == binding['packet'],
                        f'Wrong storage correction provenance: {name}')
            return result['source']

        def check(index, source):
            job = f'storage_checks/{identity}/{index}'
            audit._job_binding(job, [digest(source), digest(mother)])
            verdict = audit.outcome(job)
            if verdict is None:
                raise ValueError('Missing storage correction check: ' + job)
            if not verdict['ok']:
                raise ContractError(verdict['error'], draft=verdict.get('draft'))

        def qualify(source):
            if source == mother['framework']:
                return True, None, None
            new_key = digest(source)
            p_job, q_job = 'preparation/' + new_key, 'preflight/' + new_key
            p, q = audit.outcome(p_job), audit.outcome(q_job)
            if p is None:
                raise ValueError('Missing corrected candidate replay: ' + name)
            audit._job_binding(p_job, [digest(mother), new_key])
            if not p['ok']:
                return False, p['error'], storage_measurement(p, q)
            if q is None:
                raise ValueError('Missing corrected candidate pressure test: ' + name)
            audit._job_binding(q_job, [digest(mother), new_key, digest(p['value']), 'v5-training-pressure-1'])
            if q['value']['status'] == 'rejected':
                v = q['value']['first_violation']
                reason = (f"Training pressure exceeded {v['counter']}: {v['used']} > {v['limit']} at "
                          f"{v['family']}/{v['event']}/{v['step']}")
                return False, reason, storage_measurement(p, q)
            audit.check(q['value']['status'] in ('passed','inconclusive'), f'Invalid pressure test: {name}')
            return True, None, None

        aliases = [s for s in names if s[0] == name[0] and slots[s]['source_hash'] == key]
        other_aliases = [s for s in aliases if not needs_terminal_history(slots[s]['hypothesis'])]
        receipt, effective = correction_loop(row, facts, aliases, digest(mother), sources_used, generate, check, qualify,
                                             paired_seed=seed if branch_scoped and phase == 'meta' else None,
                                             packet=packet, other_aliases=other_aliases, qualify_other_aliases=qualify)
        if effective is not None:
            sources.update(dict.fromkeys(aliases, effective))
        if (fallback := receipt.get('alias_replacement')) is not None:
            attempt = next(a for a in receipt['attempts'] if a.get('alias_qualification', {}).get('valid'))
            job = f"storage_repairs/{identity}/{attempt['index']}"
            alternative = audit.outcome(job)['value']['source']
            audit.check(digest(alternative) == fallback['source_hash'], 'Alias source differs from its check')
            sources.update(dict.fromkeys(fallback['aliases'], alternative))
        expected[identity] = receipt
    audit.check(sealed == expected, f'Wrong {phase} storage repair evidence or attribution')
    if records is not None:
        by_slot = {slot: item for item in expected.values() for slot in item['aliases']}
        audit.check(all(row.get('resource_repair') == by_slot.get(n) for n, row in records.items()),
                    f'Wrong {phase} post-repair candidate attribution')
    return sources
