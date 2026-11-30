"""Synthetic ALFWorld event transport, replay and preflight fixtures."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from phase1_codegen.alfworld_goal import GOAL_CONTRACT, AlfworldGoalError
from phase1_codegen.hooks import HookSession, replay_episode
from phase1_codegen.outcomes import candidate_hook_failure
from phase1_codegen.program import BASELINE_SOURCE, Program
from rsi_paired.native import Native, _verify_completed
from rsi_paired.panel import V52_SMOKE, SEQUENTIAL_PROTOCOL
from rsi_paired.roles import Roles
from rsi_paired.v5_roles import proposal_contract


class Tokens:
    def count(self, text):
        return len(text.split())

    def clip(self, text, count):
        return ' '.join(text.split()[:count])


PROBE = '''def on_event(state, event, context):
    if event["type"] == "task_start":
        state = {"goal": event["goal"], "alias": event["visible"]["goal"]}
    return {"session": {}, "state": state, "memory": None}
'''
TASK = dict(id='synthetic', family='cool', environment='alfworld')
GOAL = 'put a synthetic loaf on the table.'
VISIBLE = {'obs': 'You see a table.\n\nYour task is to: ' + GOAL, 'actions_list': ['look']}


def bank(source=PROBE, protocol=V52_SMOKE):
    native = object.__new__(Native)
    native.tokenizer, native.capabilities, native.protocol = Tokens(), None, protocol
    return native._bank(Program(source), {}, TASK['family'])


def test_live_replay_and_diagnostic_use_identical_public_opening():
    memory = bank()
    session = HookSession(memory, TASK, allow_write=True)
    session.emit('task_start', {'step': 0, 'visible': VISIBLE})
    assert 'goal' not in VISIBLE
    opening = session.trace[0]
    assert opening['event']['goal'] == opening['event']['visible']['goal'] == GOAL
    assert opening['goal_binding'] == dict(contract=GOAL_CONTRACT, status='bound', source='visible.obs')
    terminal = dict(task_id=TASK['id'], family='cool', environment='alfworld', goal=GOAL,
                    history=[], score=1, done=True)
    session.finish(terminal)
    session.publish()
    assert memory.state == {'goal': GOAL, 'alias': GOAL}
    episode = dict(terminal, memory_hook=session.summary())
    for historical in (False, True):
        archive = deepcopy(episode)
        if historical:
            ev = archive['memory_hook']['events'][0]['event']
            del ev['goal'], ev['visible']['goal']
        before = deepcopy(archive)
        rebuilt = bank()
        replay_episode(rebuilt, archive)
        assert rebuilt.state == memory.state and archive == before
    missing = deepcopy(episode)
    missing['memory_hook']['events'][0]['event'] = {'type': 'task_start', 'step': 0, 'visible': {'obs': 'a room'}}
    empty_bank = bank()
    with pytest.raises(AlfworldGoalError, match='unavailable'):
        replay_episode(empty_bank, missing)
    assert empty_bank.state == {}
    diagnostic = bank(BASELINE_SOURCE)
    diagnostic.read(dict(task_id=TASK['id'], family='cool', goal='private test sentinel'), visible=VISIBLE)
    assert diagnostic.read_trace[-1]['event_visible'] == opening['event']['visible']


@pytest.mark.parametrize(('visible', 'status'), [
    ({'obs': 'You see a kitchen.'}, 'unavailable'),
    ({'obs': 'You see a kitchen.', 'goal': []}, 'invalid_visible_goal'),
    ({'obs': 'Your task is to: find a spoon.', 'goal': GOAL}, 'conflicting_public_goals'),
])
def test_missing_or_inconsistent_goal_is_audited_before_generated_execution(visible, status):
    memory = bank()
    session = HookSession(memory, TASK)
    with pytest.raises(AlfworldGoalError, match=status):
        session.emit('task_start', {'visible': visible})
    row = session.trace[0]
    assert row['status'] == 'rejected' and row['goal_binding']['status'] == status
    assert 'receipt' not in row and memory.state == {}
    assert not candidate_hook_failure(dict(error='input', program_hash=memory.program.hash,
                                           memory_hook=session.summary()), memory.program.hash)


def test_visible_goal_only_is_supported_and_other_protocols_keep_their_layout():
    hooked = HookSession(bank(), TASK)
    hooked.emit('task_start', {'visible': {'goal': GOAL}})
    assert hooked.trace[0]['goal_binding']['source'] == 'visible.goal'
    historical = HookSession(bank(BASELINE_SOURCE, SEQUENTIAL_PROTOCOL), TASK)
    historical.emit('task_start', {'visible': VISIBLE})
    assert 'goal' not in historical.trace[0]['event'] and 'goal' not in historical.trace[0]['event']['visible']


def test_proposal_contract_and_executed_preflight_agree(monkeypatch):
    adapter = SimpleNamespace(protocol=V52_SMOKE, tokens=Tokens())
    public = proposal_contract(adapter)[0]['inputs']['event']['by_type']['task_start']
    assert 'event.visible.goal' in public['goal']
    run = Program.run
    seen = []
    def capture(self, operation, state, event, context, **kwargs):
        if event['type'] == 'task_start':
            seen.append((context['alfworld_goal_contract'], event['goal'], event['visible']['goal']))
        return run(self, operation, state, event, context, **kwargs)
    monkeypatch.setattr(Program, 'run', capture)
    Roles.check(adapter, PROBE)
    assert seen == [(GOAL_CONTRACT, 'cool the synthetic item.', 'cool the synthetic item.')]


def test_completion_rejects_a_goal_not_bound_to_the_original_native_opening():
    memory = bank()
    session = HookSession(memory, TASK)
    session.emit('task_start', {'visible': VISIBLE, 'step': 0})
    episode = dict(goal=GOAL, native_recorder={'initial': dict(VISIBLE, obs='Your task is to: different item.')},
                   memory_hook={'events': session.trace})
    with pytest.raises(RuntimeError, match='recorded public opening'):
        _verify_completed(episode, TASK, 'panel', 42, [], {}, memory)
