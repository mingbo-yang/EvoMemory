"""Observational write/read receipts from already-paid development panels."""
from hashlib import sha256
import json

from evomem.common import digest


VERSION = 2


def _wire(value):
    # Generated code can observe dictionary insertion order.
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _hash_wire(value):
    return sha256(value.encode()).hexdigest()


def detail(ep, delivered, directory, result, binding):
    """Only called for the first registered task of each family."""
    relative = 'native/episodes/' + directory.parent.name
    origin = relative + '/' + directory.name
    hook = ep.get('memory_hook') or {}
    terminal = next((row['event'] for row in reversed(hook.get('events', []))
                     if row.get('status') == 'valid' and row['event']['type'] == 'task_end'), None)
    reads = {}
    for index, (slot, producer) in delivered.items():
        block = slot['memory']
        raw = producer.get('response') if producer else None
        rendered = json.dumps(block, ensure_ascii=False, indent=2) if block else ''
        reads[index] = dict(request_hash=slot['actor_request_hash'], step=slot['step'],
                            rendered_memory_json=rendered, rendered_sha256=_hash_wire(rendered),
                            packed_memory=block,
                            raw_packing_changed=None if raw is None else raw != block.get('entries', []))
    return dict(episode=origin + '/episode.json', actors=origin + '/actor.jsonl',
                completion=relative + '/complete.json', initial_snapshot_hash=binding['initial'],
                terminal_input_hash=_hash_wire(_wire(terminal['experience'])) if terminal else None,
                committed=bool(hook.get('committed')), before_hash=ep.get('memory_hash_before'),
                after_hash=ep.get('memory_hash_after'), after=result.get('snapshot'), reads=reads)


def _value_receipt(value):
    wire = _wire(value)
    return dict(value_hash=_hash_wire(wire), wire_chars=len(wire), wire_prefix=wire[:240],
                complete=len(wire) <= 240)


def _keyed(seq):
    if all(isinstance(x, dict) and isinstance(x.get('id'), str) for x in seq):
        mapped = {item['id']: item for item in seq}
        if len(mapped) == len(seq):
            return mapped
    return None


def _state_delta(before, after, task_id):
    """Describe structural changes. Only explicitly labelled id fields support entry-level claims."""
    changes = []
    named_task = set()

    def named_edits(old, new):
        added = {i: dict(index=n, **_value_receipt(new[i])) for n, i in enumerate(new) if i not in old}
        removed = {i: dict(index=n, **_value_receipt(old[i])) for n, i in enumerate(old) if i not in new}
        replaced = {i: dict(before=_value_receipt(old[i]), after=_value_receipt(new[i]))
                    for i in new if i in old and _wire(old[i]) != _wire(new[i])}
        old_common, new_common = [i for i in old if i in new], [i for i in new if i in old]
        return dict(added=added, removed=removed, replaced=replaced,
                    common_id_reordering=(dict(before=old_common, after=new_common)
                                          if old_common != new_common else None))


    def walk(left, right, path):
        if isinstance(left, list) and isinstance(right, list):
            old, new = _keyed(left), _keyed(right)
            if old is not None and new is not None and (left or right):
                presence = ('present' if task_id in new else 'absent')
                named_task.add(presence)
                if _wire(left) != _wire(right):
                    changes.append(dict(path=path, kind='id_list',
                                        **named_edits(old, new)))
                return
        if isinstance(left, dict) and isinstance(right, dict):
            if list(left) != list(right) and set(left) == set(right):
                changes.append(dict(path=path, kind='key_order_changed',
                                    order_before=list(left), order_after=list(right)))
            for key in dict.fromkeys([*left, *right]):
                child = [*path, key]
                if key in left and key in right:
                    walk(left[key], right[key], child)
                elif key in right:
                    changes.append(dict(path=child, kind='field_added', after=_value_receipt(right[key])))
                    if isinstance(right[key], (dict, list)):
                        walk(type(right[key])(), right[key], child)
                else:
                    changes.append(dict(path=child, kind='field_removed', before=_value_receipt(left[key])))
                    if isinstance(left[key], (dict, list)):
                        walk(left[key], type(left[key])(), child)
            return
        if _wire(left) != _wire(right):
            changes.append(dict(path=path, kind='value_changed', before=_value_receipt(left),
                                after=_value_receipt(right)))

    walk(before, after, [])
    presence = ('present' if 'present' in named_task else 'absent_from_inspected_id_lists' if named_task
                else 'uninterpreted_schema')
    return dict(changes=changes, incoming_task_id_after=presence)


def _write(trace, initial, initial_ref):
    sample = trace.detail
    output = dict(input_hash=sample['terminal_input_hash'], before_receipt=initial_ref,
                  after_receipt=sample['completion'] + '#/result/snapshot', episode=sample['episode'])
    if not sample['committed'] or not sample['terminal_input_hash']:
        return dict(output, status='no_committed_write')
    final = sample['after']
    if (final is None or initial['snapshot_hash'] != sample['initial_snapshot_hash']
            or initial['memory_hash'] != sample['before_hash'] or final['memory_hash'] != sample['after_hash']
            or initial['program_hash'] != final['program_hash'] or initial['family'] != final['family']
            or initial['family'] != trace.task[1]):
        raise ValueError('Candidate behavior initial/final bank differs from native receipt')
    old, new = initial['state_wire'], final['state_wire']
    return dict(output, status='observed', state_before_sha256=_hash_wire(old), state_after_sha256=_hash_wire(new),
                changed=old != new, effect='persistent_state_changed' if old != new else 'no_persistent_update',
                **_state_delta(json.loads(old), json.loads(new), trace.task[0]))


def _reads(parent, child):
    aligned = []
    for index, (a, b) in enumerate(zip(parent.requests, child.requests)):
        if a is None or b is None or a[:2] != b[:2]:
            break
        aligned.append(index)
    if not aligned:
        return dict(status='no_aligned_verified_request', aligned=0)
    changed = [i for i in aligned if parent.detail['reads'][i]['rendered_sha256']
               != child.detail['reads'][i]['rendered_sha256']]
    i = next(iter(changed), aligned[0])
    def side(trace):
        return dict(trace.detail['reads'][i], actor_ledger=trace.detail['actors'], episode=trace.detail['episode'])
    return dict(status='observed', aligned=len(aligned), differing=len(changed), attempt=i,
                matched_history_hash=parent.requests[i][0], non_system_messages_hash=parent.requests[i][1],
                parent=side(parent), candidate=side(child))


class BehaviorReport:
    """Trace proposal to observed differences; these records never feed the tournament."""
    def __init__(self, batch):
        self.batch = batch
        self.mother = json.loads((batch / 'parent_snapshot.json').read_bytes())
        self.mother_hash = digest(self.mother)
        self.parent_source_hash = digest(self.mother['framework'])
        self.banks = {self.parent_source_hash: (self.mother['memory'], 'batch/parent_snapshot.json#/memory')}

    def _bank(self, record):
        key = record['source_hash']
        if key not in self.banks:
            path = self.batch / 'jobs' / 'preparation' / key / 'result.json'
            job = json.loads(path.read_bytes())
            value = job['outcome']
            if (job['request_hash'] != digest([self.mother_hash, key])
                    or job['outcome_hash'] != digest(value) or not value['ok']):
                raise ValueError('Candidate behavior prepared memory has no bound successful job')
            self.banks[key] = value['value'], 'batch/jobs/preparation/' + key + '/result.json#/outcome/value'
        banks, origin = self.banks[key]
        if digest(banks) != record['pre_memory_hash']:
            raise ValueError('Candidate behavior reference differs from scored initial memory')
        return banks, origin

    def describe(self, records, traces, sample_indices, *, parent_reads=None):
        parent = records['parent']
        if parent['source_hash'] != self.parent_source_hash:
            raise ValueError('Candidate behavior parent mechanism differs from the sealed parent')
        claims = {}
        for slot, row in records.items():
            if slot in ('parent', 'retained'):
                continue
            if row['parent_snapshot_hash'] != self.mother_hash or row['parent_framework_hash'] != self.parent_source_hash:
                raise ValueError('Candidate behavior proposal used a different parent')
            proposal_path = self.batch / 'slots' / (slot + '.json')
            proposal = json.loads(proposal_path.read_bytes())
            if any(proposal.get(k) != row[k] for k in ('slot', 'parent_snapshot_hash', 'hypothesis', 'proposal_context_hash')):
                raise ValueError('Candidate behavior claim differs from original sealed proposal')
            item = claims[slot] = dict(hypothesis=row['hypothesis'], proposal_context_hash=row['proposal_context_hash'],
                                       proposal_receipt=f'batch/slots/{slot}.json', proposal_hash=digest(proposal),
                                       submitted_source_hash=proposal['source_hash'], candidate_source_hash=row['source_hash'],
                                       draft_source_hashes=[digest(d['source']) for d in proposal.get('drafts', [])
                                                            if isinstance(d.get('source'), str)],
                                       success_count=row.get('success_count'),
                                       parent_source_hash=self.parent_source_hash, parent_snapshot_hash=self.mother_hash,
                                       rejection_stage=row.get('rejection_stage'), error=row.get('error'), samples=[])
            if slot not in traces:
                item['status'] = 'not_evaluated'
                continue
            parents, parent_ref = self._bank(parent)
            children, child_ref = self._bank(row)
            item['all_panel_read_tasks'] = (parent_reads or {}).get(slot)
            observed_difference = False
            compared = 0
            for i in sample_indices:
                a, b = traces['parent'][i], traces[slot][i]
                if a.task != b.task:
                    raise ValueError('Candidate behavior tasks or seeds differ')
                task_id, family, seed, env_seed = a.task
                reads = _reads(a, b)
                left = _write(a, parents[family], parent_ref + '/' + family)
                right = _write(b, children[family], child_ref + '/' + family)
                writes = dict(parent=left, candidate=right, status='unavailable')
                if left['status'] == right['status'] == 'observed':
                    if left['input_hash'] != right['input_hash']:
                        writes['status'] = 'different_terminal_inputs'
                    else:
                        # Equal trajectories isolate the external input. Initial banks can differ after replay.
                        same_bank = left['state_before_sha256'] == right['state_before_sha256']
                        writes.update(status='matched_external_input', identical_prior_state=same_bank,
                                      different_observed_edits=left['changes'] != right['changes'])
                        compared += 1
                        observed_difference |= writes['different_observed_edits']
                if reads['status'] == 'observed':
                    compared += 1
                    observed_difference |= reads['differing'] > 0
                item['samples'].append(dict(panel_index=i, task_id=task_id, family=family,
                                            seed=seed, environment_seed=env_seed, read=reads, write=writes))
            outside = (item['all_panel_read_tasks'] or {}).get('different', 0) > 0
            item['status'] = ('observed_difference' if observed_difference else
                              'read_difference_outside_detailed_samples' if outside else
                              'no_observed_change_on_compared_inputs' if compared else 'no_comparable_inputs')
        return dict(scope='first registered development panel task per family; exact matched request prefix '
                    'for reads (first differing pair shown, otherwise first aligned pair); '
                    'whole native episode transaction for writes; differences are local to observed samples',
                    slots=claims)
