"""Synthetic contract and snapshot tests for candidate-owned family capacity."""
from types import SimpleNamespace

import pytest

from phase1_codegen.hooks import HookSession, replay_episode
from phase1_codegen.memory import canonical, digest
from phase1_codegen.policy import GeneratedBudgetExceeded, Rejected
from phase1_codegen.program import Program
from phase1_codegen.storage_budget import requested_capacities
from rsi_paired.audit import Audit
from rsi_paired.native import Native
from rsi_paired.panel import V5_FORMAL, V51_FORMAL
from rsi_paired.roles import Roles
from rsi_paired.workflow import ContractError


SOURCE = '''def on_event(state, event, context):
    budget = event.get("storage_budget", {})
    if event["type"] == "task_start":
        state = {"start": budget}
    elif event["type"] == "task_end":
        state = {"end": budget, "start": state["start"], "text": event["experience"]["goal"]}
    return {"state": state, "memory": None, "session": event["session"]}
'''
HEADER = '# memory_capacity_tokens: {"cool": 24576, "heat": 4096}\n'


class CharacterTokens:
    def count(self, text):
        return len(text)


def native(protocol):
    adapter = object.__new__(Native)
    adapter.protocol = protocol
    adapter.tokenizer = CharacterTokens()
    adapter.capabilities = None
    return adapter


def transaction(bank, family, text):
    task = dict(id='dummy', environment='alfworld', family=family)
    experience = dict(task_id=task['id'], environment='alfworld', family=family,
                      goal=text, history=[], score=1, error=None)
    session = HookSession(bank, task, allow_write=True)
    session.emit('task_start', {'visible': {'goal': text}, 'step': 0})
    session.finish(experience)
    session.publish()
    return dict(experience, memory_hook=session.summary())


@pytest.mark.parametrize('bad', ['{"cool": true}', '{"cool": 4095}', '{"cool": 32769}', '[]',
                                 '{"other": 16384}', '{"cool": 4096,"cool":8192}', 'null', '{oops}'])
def test_invalid_declaration_gets_slot_contract_error(bad):
    source = '# memory_capacity_tokens: ' + bad + '\n' + SOURCE
    with pytest.raises(ContractError, match='memory_capacity_tokens') as error:
        Roles.check(SimpleNamespace(protocol=V51_FORMAL), source)
    assert error.value.draft == source


def test_actual_header_only_and_mutation_safe():
    assert requested_capacities('# harmless comment\n' + SOURCE) == {}
    multiline = 'def on_event(state, event, context):\n    text = """\n' + HEADER + '"""\n    return state\n'
    assert requested_capacities(multiline) == {}
    for invalid in (HEADER + HEADER + SOURCE, '  ' + HEADER + SOURCE):
        with pytest.raises(Rejected, match='column-zero'):
            requested_capacities(invalid)
    requested_capacities(HEADER + SOURCE).clear()
    assert requested_capacities(HEADER + SOURCE) == {'cool': 24576, 'heat': 4096}


def test_source_budget_applies_to_every_hook_and_replay_recomputes_it():
    adapter = native(V51_FORMAL)
    program = Program(HEADER + SOURCE)
    cool = adapter._bank(program, {}, 'cool')
    assert cool.capacity == 24576 and cool.read_budget == 2048
    assert adapter._bank(program, {}, 'clean').capacity == 16384
    ep = transaction(cool, 'cool', 'a' * 17000)
    start = cool.state['start']
    assert start == dict(used_tokens=2, remaining_tokens=24574, capacity_tokens=24576)
    end = cool.state['end']
    assert end['used_tokens'] == len(canonical(dict(start=start)))
    assert end['remaining_tokens'] == cool.capacity - end['used_tokens']
    assert all('storage_budget' not in row['event'] for row in ep['memory_hook']['events'])
    assert [row['storage_budget'] for row in ep['memory_hook']['events']] == [start, end]
    # Replay requires only the same external events; the candidate gets its own storage meter.
    newer = adapter._bank(Program(HEADER.replace('24576', '32768') + SOURCE), {}, 'cool')
    replay_episode(newer, ep)
    assert newer.state['end']['capacity_tokens'] == 32768
    high_water = cool.export_snapshot()
    restored = adapter._bank(program, {'cool': high_water}, 'cool')
    assert restored.export_snapshot() == high_water and high_water['stored_tokens'] > 16384
    heat = adapter._bank(program, {}, 'heat')
    original = heat.export_snapshot()
    with pytest.raises(GeneratedBudgetExceeded) as error:
        transaction(heat, 'heat', 'a' * 5000)
    assert error.value.budget_violation['limit'] == 4096
    assert heat.export_snapshot() == original


def test_legacy_snapshot_is_separate_and_capacity_cannot_be_escalated():
    source = HEADER + SOURCE
    program = Program(source)
    old = native(V5_FORMAL)._bank(program, {}, 'cool')
    assert old.capacity == 16384
    transaction(old, 'cool', 'old')
    assert old.state['start'] == {}
    upgraded = native(V51_FORMAL)
    with pytest.raises(Rejected):
        upgraded._bank(program, {'cool': old.export_snapshot()}, 'cool')
    new = upgraded._bank(program, {}, 'cool')
    transaction(new, 'cool', 'new')
    saved = new.export_snapshot()
    with pytest.raises(Rejected):
        native(V5_FORMAL)._bank(program, {'cool': saved}, 'cool')
    # Even with recalculated outer hash the host derives the capacity from original source.
    altered = dict(saved, capacity=32768)
    altered['snapshot_hash'] = digest({k:v for k,v in altered.items() if k != 'snapshot_hash'})
    with pytest.raises(Rejected, match='budget mismatch'):
        upgraded._bank(program, {'cool': altered}, 'cool')
    with pytest.raises(Rejected, match='storage_budget'):
        HookSession(new, {'id':'x', 'family':'cool'}).emit('task_start', {'storage_budget': {'remaining_tokens': 1}})
    audit = Audit.__new__(Audit)
    audit.errors = []
    audit._check_storage(source, 'cool', saved)
    assert not audit.errors
    audit._check_storage(source, 'cool', altered)
    assert audit.errors
