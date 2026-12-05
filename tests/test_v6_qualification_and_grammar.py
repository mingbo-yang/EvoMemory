"""Regression cases for v6.2's public-input repairs and role-only decoding."""
import json
from types import SimpleNamespace

import pytest

from phase1_codegen.policy import Rejected
from phase1_codegen.program import nullable_terminal_violation
from rsi_paired import role_grammar
from rsi_paired.panel import V6_PROTOCOL
from rsi_paired.v51_resource_repair import repair_instruction, storage_measurement
from rsi_paired.workflow import ContractError
from tests.test_rsi_roles import roles


def test_only_observed_public_contract_failures_are_repairable():
    event = dict(type='task_end', experience={'score': None})
    error = Rejected("numeric error in candidate text")
    assert nullable_terminal_violation(error, event) is None
    error.worker_type_error = "'<' not supported between instances of 'NoneType' and 'int'"
    failure = nullable_terminal_violation(error, event)
    assert failure['operation'] == '<'
    for other in (dict(type='before_action', experience={'score': None}),
                  dict(type='task_end', experience={'score': 0}), dict(type='task_end', experience={})):
        assert nullable_terminal_violation(error, other) is None
    item = dict(failure, family='hotpotqa', event='task_end', step=3, private_episode_id='private')
    data = dict(ok=False, public_event_violation=item)
    assert storage_measurement(data, None) is None
    facts = storage_measurement(data, None, extended=True)
    assert 'private_episode_id' not in facts
    assert 'missing feedback' in repair_instruction(facts)


@pytest.mark.parametrize('environment', ['apps', 'hotpotqa'])
def test_nullable_precheck_exercises_real_worker(tmp_path, environment):
    r, _ = roles(tmp_path, {})
    r.native = SimpleNamespace(environment=environment)
    r.protocol = V6_PROTOCOL
    r.implementation_version = 'evomemory-v6.2'
    source = """def on_event(state, event, context):
    if event.get('type') == 'task_end':
        state['score'] = float(event['experience']['score'])
    return {'state': state, 'session': {}, 'memory': None}
"""
    with pytest.raises(ContractError, match='Public terminal score may be null'):
        r.check(source)
    r.check(source.replace("state['score'] = float(event['experience']['score'])",
                           "state['score'] = event['experience']['score']"))


def test_v62_sends_one_grammar_and_checks_actual_output(tmp_path, monkeypatch):
    grammar = 'root ::= "{" "}"'
    monkeypatch.setattr(role_grammar, 'bounded_grammar', lambda schema: grammar)
    r, requests = roles(tmp_path, {'source': 'def f():\n    return 1'})
    r.implementation_version = 'evomemory-v6.2'
    r._call('propose', 'instructions', {}, 42)
    assert requests[0]['structured_outputs'] == {'grammar': grammar}
    assert 'response_format' not in requests[0]
    intent, = list(r.root.glob('requests/*/intent.json'))
    assert json.loads(intent.read_text())['role_schema']['required'] == ['source']
    other, _ = roles(tmp_path/'invalid', {'wrong': 10})
    other.implementation_version = r.implementation_version
    with pytest.raises(ContractError, match='Invalid propose output'):
        other._call('propose', 'instructions', {}, 42)
