"""Synthetic sealed observations for the development-only candidate behavior report."""
import json

import pytest

from evomem.common import digest
from rsi_paired.candidate_behavior import BehaviorReport, _reads, _state_delta, _write
from rsi_paired.comparison import _trace
from tests.test_rsi_family_comparison import make_episode


def test_structural_writes_keep_record_ids_content_order_and_uninterpreted_values():
    def row(i, body):
        return dict(id=i, experience=body)
    before = dict(rows=[row('a', 'alpha'), row('b', 'beta'), row('d', 'old'), row('e', 'same')], n=1)
    after = dict(rows=[row('e', 'same'), row('b', 'beta'), row('d', 'new'), row('task', 'saved')], n=2)
    delta = _state_delta(before, after, 'task')
    rows, count = delta['changes']
    assert rows['path'] == ['rows'] and rows['added']['task']['index'] == 3
    assert rows['removed']['a']['index'] == 0 and set(rows['replaced']) == {'d'}
    assert rows['common_id_reordering'] == dict(before=['b','d','e'], after=['e','b','d'])
    assert count['kind'] == 'value_changed' and delta['incoming_task_id_after'] == 'present'
    assert _state_delta(after, after, 'absent') == dict(changes=[], incoming_task_id_after='absent_from_inspected_id_lists')
    opaque = _state_delta({'records': ['x', 'y']}, {'records':['y']}, 'task')
    assert opaque['incoming_task_id_after'] == 'uninterpreted_schema'
    assert [c['kind'] for c in opaque['changes']] == ['value_changed']


def _fixture(tmp_path, packed, raw, action='step', terminal='visible input', after=None):
    ep, actors = make_episode([(action, 'feedback'), ('done', 'finished')], [], updates={1: (raw, packed)})
    ep['memory_hash_before'] = 'before'
    ep['memory_hash_after'] = 'after'
    ep['memory_hook']['committed'] = True
    ep['memory_hook']['events'].append(dict(status='valid', event=dict(type='task_end', experience={'history':terminal})))
    initial = dict(snapshot_hash='initial', memory_hash='before', family='simple', program_hash='source', state_wire='{}')
    result = dict(snapshot=dict(initial, memory_hash='after', state_wire=json.dumps(after or {})))
    return _trace(ep, actors, sample=(tmp_path/'dir'/'attempt-0', result, {'initial':'initial'})), initial


def test_full_packed_actor_blocks_follow_verified_common_input_only(tmp_path):
    def entry(i, suffix):
        return dict(id=i, experience='long shared part ' * 40 + suffix)
    raw = [entry('long', 'unpacked'), entry('second', 'omitted')]
    left, _ = _fixture(tmp_path, [entry('long', 'ACTOR_SEES_THIS')], raw)
    right, _ = _fixture(tmp_path, [entry('different', 'OTHER'), entry('long', 'kept')], raw)
    read = _reads(left, right)
    assert read['attempt'] == 1 and read['differing'] == 1
    assert read['parent']['packed_memory']['entries'] == [entry('long', 'ACTOR_SEES_THIS')]
    assert read['candidate']['packed_memory']['entries'] == [entry('different', 'OTHER'), entry('long', 'kept')]
    assert read['parent']['raw_packing_changed'] and read['candidate']['request_hash']
    diverged, _ = _fixture(tmp_path, raw, raw, action='another action')
    compared = _reads(left, diverged)
    assert compared['aligned'] == 1 and compared['differing'] == 0 and compared['attempt'] == 0


def test_writes_require_bound_before_after_and_keep_input_identity(tmp_path):
    left, bank = _fixture(tmp_path, [], [], terminal='A')
    right, _ = _fixture(tmp_path, [], [], terminal='B', after={'count':1})
    a, b = _write(left, bank, 'source.json'), _write(right, bank, 'source.json')
    assert a['effect'] == 'no_persistent_update' and b['effect'] == 'persistent_state_changed'
    assert a['input_hash'] != b['input_hash']
    with pytest.raises(ValueError, match='bank differs'):
        _write(right, dict(bank, snapshot_hash='different'), 'bad')


def test_unevaluated_proposal_keeps_claim_parent_and_rejection_and_detects_changed_claim(tmp_path):
    def save(name, value):
        dst = tmp_path/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(value))
    mother = dict(framework='parent code', memory={})
    parent = dict(source_hash=digest(mother['framework']))
    row = dict(slot='P1', source_hash=digest('rejected code'), hypothesis={'expected_behavior':'synthetic claim'},
               parent_framework_hash=parent['source_hash'], proposal_context_hash='public',
               parent_snapshot_hash=digest(mother), error='pressure exceeded', rejection_stage='preflight')
    save('parent_snapshot.json', mother)
    save('slots/P1.json', row)
    builder = BehaviorReport(tmp_path)
    report = builder.describe(dict(parent=parent, P1=row), {}, [])['slots']['P1']
    assert report['status'] == 'not_evaluated' and report['samples'] == []
    assert report['hypothesis'] == row['hypothesis'] and report['rejection_stage'] == 'preflight'
    with pytest.raises(ValueError, match='original sealed proposal'):
        builder.describe(dict(parent=parent, P1=dict(row, hypothesis={'wrong':True})), {}, [])


@pytest.mark.parametrize(('terminal', 'expected'), [('first', 'no_observed_change_on_compared_inputs'),
                                                    ('different', 'no_observed_change_on_compared_inputs')])
def test_paired_observations_bind_prepared_banks_and_distinguish_terminal_inputs(tmp_path, terminal, expected):
    parent, bank = _fixture(tmp_path, [], [], terminal='first')
    child, _ = _fixture(tmp_path, [], [], terminal=terminal)
    prepared = {'simple':bank}
    mother = {'framework':'parent', 'memory':prepared}
    parent_key, source = digest('parent'), digest('new implementation')
    def save(name, value):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    save('parent_snapshot.json', mother)
    outcome = dict(ok=True, value=prepared)
    save(f'jobs/preparation/{source}/result.json', dict(outcome=outcome, outcome_hash=digest(outcome),
                                                      request_hash=digest([digest(mother), source])))
    row = dict(slot='P1', source_hash=source, parent_snapshot_hash=digest(mother), hypothesis={'change':'test'},
               parent_framework_hash=parent_key, proposal_context_hash='public', pre_memory_hash=digest(prepared))
    save('slots/P1.json', row)
    records = dict(parent=dict(source_hash=parent_key, pre_memory_hash=digest(prepared)), P1=row)
    opts = dict(parent_reads={'P1':{'different':0}})
    report = BehaviorReport(tmp_path).describe(records, {'parent':[parent], 'P1':[child]}, [0], **opts)['slots']['P1']
    assert report['status'] == expected
    write = report['samples'][0]['write']
    if terminal == 'first':
        assert write['status'] == 'matched_external_input' and write['identical_prior_state']
        assert write['different_observed_edits'] is False
    else:
        assert write['status'] == 'different_terminal_inputs' and 'different_observed_edits' not in write
    assert report['samples'][0]['read']['parent']['rendered_memory_json'] == ''
    records['P1']['pre_memory_hash'] = 'wrong'
    with pytest.raises(ValueError, match='scored initial memory'):
        BehaviorReport(tmp_path).describe(records, {'parent':[parent], 'P1':[child]}, [0], **opts)


def test_seal_resume_and_concurrent_writes_use_registered_version(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from rsi_paired.comparison import candidate_differences
    from rsi_paired.panel import save_registration

    def stage(name):
        path = tmp_path/name
        batch = path/'batch'
        batch.mkdir(parents=True)
        parent = dict(valid=True, source='original', source_hash=digest('original'))
        for record, value in {
            'commit': {'state': {'history':[{'status':'not_triggered'}]}},
            'parent_snapshot': dict(framework='original', memory={}),
            'primary_results': dict(parent=parent),
            'primary_execution': dict(status='skipped_no_new_mechanism', native_task_instances=0, physical_panels=0),
        }.items():
            (batch/(record+'.json')).write_text(json.dumps(value))
        return path
    old = stage('old')
    old_report = candidate_differences(old)
    assert old_report['version'] == 1 and 'candidate_behavior' not in old_report['primary']
    save_registration(old/'candidate_differences.json', old_report)
    # Simulate a crash after publishing the report but before publishing round completion.
    save_registration(old/'candidate_differences.json', candidate_differences(old))
    assert candidate_differences(old, behavior_version=2)['primary']['candidate_behavior']['slots'] == {}
    assert json.loads((old/'candidate_differences.json').read_bytes()) == old_report
    new = stage('new')
    (new/'runtime.json').write_text(json.dumps({'candidate_behavior_version':2}))
    def seal(_):
        report = candidate_differences(new)
        save_registration(new/'candidate_differences.json', report)
        return report
    with ThreadPoolExecutor(2) as pool:
        first, second = list(pool.map(seal, range(2)))
    assert first == second == json.loads((new/'candidate_differences.json').read_bytes())
    assert first['version'] == 2 and first['primary']['candidate_behavior']['slots'] == {}
    with pytest.raises(ValueError, match='Unknown registered'):
        candidate_differences(new, behavior_version=False)
