"""Observe actual rendered memory and committed writes on preregistered development inputs."""
from collections import Counter

from .candidate_behavior import _reads, _write
from .comparison import _load_trace
from .workflow import _read, digest


def _auxiliary(episode, stage):
    """Only report directly observable auxiliary outcomes, never infer what generated code parsed."""
    outcomes = Counter()
    costs = Counter()
    for event in episode['memory_hook']['events']:
        if event['status'] == 'rejected':
            outcomes['rejected_event'] += 1
        for call in event.get('receipt', {}).get('capability_calls', []):
            receipt = call['receipt']
            key = receipt['cache_key']
            if not isinstance(key, str) or len(key) != 64 or not set(key) <= set('0123456789abcdef'):
                raise ValueError('Malformed native capability cache key')
            record = _read(stage / 'capabilities' / 'cache' / (key + '.json'))
            fingerprint = record.pop('record_hash')
            if fingerprint != receipt['cache_record_hash'] or digest(record) != fingerprint or record['key'] != key:
                raise ValueError('Behavior observation references a changed capability result')
            value = record['value']
            if not record['ok']:
                status = 'model_error'
            elif isinstance(value, dict) and value.get('truncated'):
                status = 'truncated'
            elif isinstance(value, dict) and isinstance(value.get('text'), str):
                status = 'literal_None' if value['text'].strip() == 'None' else 'text'
            else:
                status = 'other'
            outcomes[status] += 1
            costs['physical_calls'] += int(receipt['physical'])
            for measure in ('prompt_tokens', 'completion_tokens'):
                costs[measure] += receipt['usage'].get(measure, 0)
    return dict(outcomes=dict(outcomes), observed_cost=dict(costs))


def _receipt(batch, native_id):
    native = batch.parent / 'native' / 'episodes' / native_id
    archived = _read(native / 'complete.json')
    if digest(archived['binding']) != native_id or digest(archived['result']) != archived['result_hash']:
        raise ValueError('Changed native behavior receipt')
    return native, archived['binding'], archived['result']


def _sample(batch, key, inputs, screened, indices):
    source, banks = inputs[key]
    folder = batch / 'jobs' / 'screen' / key / 'private'
    sealed = _read(folder / 'branch-complete.json')
    if sealed['branch_hash'] != digest(screened[key]):
        raise ValueError('Behavior branch differs from scored screen')
    result = {}
    preceding = {}
    seen = {}
    for index, row in enumerate(screened[key]['rows']):
        family = row['family']
        preceding[index] = seen.get(family)
        seen[family] = index
    for index in indices:
        native, binding, receipt = _receipt(batch, sealed['receipts'][index])
        directory = native / receipt['attempt']
        row = screened[key]['rows'][index]
        trace = _load_trace((directory, binding['source'], receipt, binding), row, source,
                            sampled=True, rendered_comparison=True)
        family = row['family']
        previous = preceding[index]
        initial = banks.get(family)
        initial_ref = 'screen_input/' + key + '/' + family
        if previous is not None:
            native_before, _, previous_receipt = _receipt(batch, sealed['receipts'][previous])
            initial = previous_receipt['snapshot']
            initial_ref = 'native/episodes/' + native_before.name + '/complete.json#/result/snapshot'
        if initial is not None:
            write = _write(trace, initial, initial_ref)
        else:
            write = dict(status='no_registered_prior_snapshot', input_hash=trace.detail['terminal_input_hash'])
        auxiliary = _auxiliary(_read(directory / 'episode.json'), batch.parent)
        result[index] = (trace, write, auxiliary)
    return result


def record_behavior(journal, inputs, screened, parent):
    """Detailed private native receipts and compact public observations, no additional execution."""
    if len(screened) < 2:
        return {}
    # Reserve deterministic sample locations independently of outcomes or hypotheses.
    families = {}
    for i, row in enumerate(screened[parent]['rows']):
        families.setdefault(row['family'], []).append(i)
    # Three independently-of-outcome positions cover early and established banks.
    sampled = [(family, index) for family, indices in families.items()
               for index in sorted({indices[0], indices[len(indices) // 2], indices[-1]})]
    indices = [i for _, i in sampled]
    parent_samples = _sample(journal.root, parent, inputs, screened, indices)
    public = {}
    for key in sorted(set(screened) - {parent}):
        details, samples = {}, []
        child = _sample(journal.root, key, inputs, screened, indices)
        for family, i in sampled:
            a, old, base_calls = parent_samples[i]
            b, new, calls = child[i]
            if a.task != b.task:
                raise ValueError('Candidate behavior comparison lost its task/seed pairing')
            reads = _reads(a, b)
            same_input = bool(old.get('input_hash') and old['input_hash'] == new.get('input_hash'))
            different_edits = (old['changes'] != new['changes'] if same_input
                               and old['status'] == new['status'] == 'observed' else None)
            details[str(i)] = dict(task_id=a.task[0], read=reads, parent_write=old, candidate_write=new,
                                   external_write_input_equal=same_input, different_observed_edits=different_edits,
                                   parent_auxiliary=base_calls, candidate_auxiliary=calls)
            sample = dict(family=family, task_id=a.task[0], aligned_actor_requests=reads['aligned'],
                          different_rendered_memory=reads.get('differing'), matched_write_input=same_input,
                          different_observed_edits=different_edits, auxiliary=calls)
            if reads.get('differing'):
                sample['first_changed_actor_step'] = reads['candidate']['step']
            if old['status'] == new['status'] == 'observed':
                sample['writes'] = {label: dict(changed=w['changed'], incoming=w['incoming_task_id_after'],
                    changes=dict(Counter(v['kind'] for v in w['changes']))) for label, w in [('parent', old), ('candidate', new)]}
            samples.append(sample)
        journal.seal('candidate_behavior/' + key, details)
        public[key] = dict(scope='first/middle/last registered screen task per family, matched histories only',
                           receipt_hash=digest(details), samples=samples)
    return public
