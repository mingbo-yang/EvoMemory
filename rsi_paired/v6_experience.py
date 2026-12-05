"""Public, receipt-bound mechanism changes from completed v6 rounds."""
from difflib import unified_diff

from evomem.common import dumps
from phase1_codegen.experience import RETRIEVAL_LIMIT, RETRIEVAL_TOKENS
from .roles import _safe_diff_line
from .workflow import _read, digest


BANK_COLUMNS = ('completed', 'not_completed', 'observed_before', 'empty_before', 'missing_before',
                'observed_after', 'empty_after', 'missing_after')


def bank_observations(streams):
    """Summarize exact empty JSON banks from the existing 240-character native snapshot prefixes."""
    counts = {}
    for label, rows in streams.items():
        if rows is None:
            counts[label] = None
            continue
        families = {}
        for row in rows:
            family = row['family']
            if family not in families:
                families[family] = dict.fromkeys(BANK_COLUMNS, 0)
            values = families[family]
            if row['status'] != 'completed':
                values['not_completed'] += 1
                continue
            values['completed'] += 1
            evidence = row.get('evidence') or {}
            for side in ('before', 'after'):
                sample = evidence.get('storage_sample_' + side)
                if isinstance(sample, str) and len(sample) >= 2 and sample.startswith('{'):
                    values['observed_' + side] += 1
                    # A native JSON object longer than two characters cannot have this as its 240-char prefix.
                    values['empty_' + side] += sample == '{}'
                else:
                    values['missing_' + side] += 1
        counts[label] = {family: list(values.values()) for family, values in families.items()}
    return dict(columns=list(BANK_COLUMNS), counts_by_family=counts,
                scope='Completed episode boundaries only. Empty means exactly {}. Nonempty does not prove retrieval; '
                      'an unobserved boundary supplies no measurement.')


def _source_change(parent, source):
    """A bounded excerpt of submitted code, independent of the author's claim."""
    if source is None:
        return None
    lines = list(unified_diff(parent.splitlines(), source.splitlines(), n=0, lineterm=''))[2:]
    changed = [line for line in lines if line.startswith(('+', '-'))]
    fragments = []
    for line in changed:
        public = _safe_diff_line(line)
        if public and public[1:].strip():
            fragments.append(public[:180])
            if len(fragments) == 6:
                break
    return dict(added=sum(line[0] == '+' for line in changed), removed=sum(line[0] == '-' for line in changed),
                diff_hash=digest(lines), partial_code=fragments)


def _comparison(panel, key, parent):
    if key not in panel:
        return None
    control, candidate = panel[parent], panel[key]
    wins = losses = 0
    changed_families = set()
    for old, new in zip(control, candidate, strict=True):
        if (old['task_id'], old['family']) != (new['task_id'], new['family']):
            raise ValueError('Unpaired historical mechanism comparison')
        if old['score'] != new['score']:
            changed_families.add(old['family'])
        wins += new['score'] > old['score']
        losses += new['score'] < old['score']
    return dict(tasks=len(candidate), successes=sum(row['score'] for row in candidate),
                wins_vs_parent=wins, losses_vs_parent=losses, changed_families=sorted(changed_families))


def _source(batch, slot, expected):
    if expected is None:
        return None
    # The sealed slot precedes storage repair. Only use bytes that match the
    # final post-qualification receipt, including a repair paid for by an alias.
    source = _read(batch / 'slots' / (slot + '.json'))['source']
    if digest(source) == expected:
        return source
    for path in sorted((batch / 'jobs/storage_repairs').glob(f'{slot[0]}-*/*/result.json')):
        outcome = _read(path)['outcome']
        if outcome['ok'] and digest(outcome['value']['source']) == expected:
            return outcome['value']['source']
    raise ValueError(f'Cannot verify the final source of experience {slot}')


def round_experience(batch, mother, feedback):
    """Works with the original sealed v6 journals as well as new checkpoints."""
    records = {}
    bundle = dict(round=feedback['round'], feedback_hash=digest(feedback), records=records)
    path = batch / 'v6_proposals.json'
    if not path.exists():
        if 'proposal_groups' in feedback:
            raise ValueError('Missing historical proposal receipts')
        return bundle
    proposals = _read(path)['branches']
    parent = feedback['shortlist']['parent']
    registered = feedback['mechanisms']
    if registered[parent]['source_hash'] != digest(mother):
        raise ValueError('Historical parent differs from the registered source')
    by_slot = {slot: key for key, item in registered.items() for slot in item['labels']}
    for branch, proposal in sorted(proposals.items()):
        group = proposal['group']
        if group != feedback['proposal_groups'][branch]:
            raise ValueError('Historical group differs from its sealed feedback')
        for slot, receipt in sorted(proposal['slots'].items()):
            source = _source(batch, slot, receipt['source_hash'])
            parent_copy = receipt['valid'] and source == mother
            key = parent if parent_copy else by_slot.get(slot)
            if key is not None and (not receipt['valid'] or receipt['source_hash'] != registered[key]['source_hash']):
                raise ValueError('Historical scored slot differs from its final receipt')
            if receipt['valid'] and key is None:
                raise ValueError('Qualified historical slot has no registration')
            repair = receipt.get('resource_repair') or {}
            records[slot] = dict(
                hypothesis=receipt['hypothesis'], parent_source_hash=digest(mother),
                source_hash=receipt['source_hash'], actual_edit=_source_change(mother, source),
                admission=dict(valid=receipt['valid'], parent_copy=parent_copy, syntax_repairs=receipt['syntax_repairs'],
                               duplicate_replacement=receipt['duplicate'], resource_repair=repair.get('generation'),
                               resource_attempts=len(repair.get('attempts', [])), error_excerpt=(receipt['error'] or '')[:180]),
                screen=_comparison(feedback['screen'], key, parent), confirm=_comparison(feedback['confirm'], key, parent),
                selected_mechanism=key == feedback['decision']['selected'], retained_roles=branch == feedback['retained_branch'],
                slot_receipt_hash=digest(receipt))
            guard = 'terminal_score_guard_line_leaving_state_unchanged'
            if guard in receipt:
                records[slot]['admission'][guard] = receipt[guard]
            if 'experience_source' in receipt['hypothesis']:
                records[slot]['observed_banks'] = bank_observations({
                    phase: feedback[phase].get(key) for phase in ('screen', 'confirm')})
            if slot in repair.get('alias_replacement', {}).get('aliases', ()):
                records[slot]['admission']['qualified_shared_draft'] = True
            if 'candidate_behavior' in feedback:
                observation = feedback['candidate_behavior'].get(key)
                if observation is not None:
                    # Keep an independently checkable reference to the complete sample.
                    # The shared role-history budget also covers observations.
                    samples = observation['samples']
                    records[slot]['behavior'] = dict(scope=observation['scope'], receipt_hash=observation['receipt_hash'],
                        aligned_actor_requests=sum(item['aligned_actor_requests'] for item in samples),
                        different_rendered_memory=sum(item['different_rendered_memory'] or 0 for item in samples),
                        matched_writes=sum(item['different_observed_edits'] is not None for item in samples),
                        differing_writes=sum(item['different_observed_edits'] is True for item in samples),
                        sample=next((item for item in samples if item['different_rendered_memory']
                                     or item['different_observed_edits']), samples[0]))
                else:
                    records[slot]['behavior'] = dict(scope='no separate screened sample',
                        status='parent_copy' if parent_copy else 'unavailable')
    return bundle


def select(rounds, history, mother, observed, tokenizer):
    """Prefer the current lineage, then affected families with observed failures, then recency."""
    if len(history) != len(rounds):
        raise ValueError('Missing completed rounds in evolution experience')
    parent_hash = digest(mother)
    failures = {family: score['tasks'] - score['successes'] for family, score in observed.items()}
    ranked = []
    for index, (bundle, event) in enumerate(zip(rounds, history, strict=True), 1):
        if (bundle['round'] != event['round'] or bundle['round'] != index
                or bundle['feedback_hash'] != event['feedback_hash']):
            raise ValueError('Historical experience is not bound to the committed round')
        for slot, record in sorted(bundle['records'].items()):
            ref = f'experience.r{index}.{slot}'
            compared = [record[k] for k in ('screen', 'confirm') if record[k] is not None]
            families = {family for panel in compared for family in panel['changed_families']}
            # Failed admission can still yield a relevant experiment for a cited family.
            for cite in record['hypothesis']['evidence_ids']:
                families.update(f for f in failures if f in cite.split('.'))
            lineage = parent_hash in (record['parent_source_hash'], record['source_hash'])
            relevance = sum(failures.get(f, 0) for f in families)
            priority = (not lineage, -relevance, -index, slot)
            ranked.append((priority, ref, dict(record, feedback_hash=bundle['feedback_hash'])))
    selected = {}
    for _, ref, record in sorted(ranked):
        with_record = {**selected, ref: record}
        if tokenizer.count(dumps(with_record)) <= RETRIEVAL_TOKENS:
            selected = with_record
        if len(selected) == RETRIEVAL_LIMIT:
            break
    return selected
