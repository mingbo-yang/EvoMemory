"""Synthetic wire and event-source tampering cases for the v5.4 audit."""
from copy import deepcopy
import json

import pytest

from phase1_codegen.program import BASELINE_SOURCE, Program
from rsi_paired.audit import Audit
from rsi_paired.coevolution_audit import _diagnosis, _diagnosis_facts, _wire
from rsi_paired.coevolution_roles import _learning_counts
from rsi_paired.panel import V52_SMOKE
from rsi_paired.roles import Roles, _format
from rsi_paired.v5_role_facts import build_facts, quotes
from rsi_paired.workflow import digest
from tests.test_rsi_coevolution_roles import roles


def row(family, task, score):
    return dict(task_id=task, family=family, score=score, status='completed', episode_hash=digest(task), phase='learning')


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def save_job(audit, name, value):
    outcome = dict(ok=True, value=value)
    write(audit.batch / 'jobs' / name / 'result.json', dict(outcome=outcome, outcome_hash=digest(outcome)))


@pytest.mark.parametrize('tamper', ['wrong_score', 'wrong_hash', 'stale_scope', 'scored_absent', 'wrong_branch'])
def test_all_sealed_stages_use_original_learning_and_screening_outcomes(tmp_path, tamper):
    audit = Audit(tmp_path)
    api, _ = roles(tmp_path / 'r', lambda *args: None)
    api.protocol, api.development_facts = V52_SMOKE, True
    mother = {'learning_hash': 'synthetic'}
    learn = [row('clean', 'l1', 1), row('clean', 'l2', 0), row('two', 'l3', 0)]
    screen = {'parent': {'evaluation': [row('two', 'p', 1)]}, 'P1': {'evaluation': [row('two', 'p', 0)]},
              'P2': {'valid': False}}
    pre_d, old_d, new_d = ({'findings': [], 'evidence_hash': n} for n in ('pre', 'old', 'new'))
    save_job(audit, 'pre_review', pre_d)
    save_job(audit, 'paired_diagnoses/O', old_d)
    save_job(audit, 'paired_diagnoses/N', new_d)
    save_job(audit, 'revision', {'reviewer': 'new'})
    write(audit.batch / 'starting_state.json', {'reviewer': 'old'})
    pre = api.compress(dict(phase='primary', parent_snapshot_hash=digest(mother), diagnosis=pre_d,
                            history=[], recent_learning=learn, evidence_ids=[]))
    write(audit.batch / 'H_pre.json', pre)
    audit.development_packet('H_pre', mother, learn)
    for name, diagnosis in [('H_shared', pre_d), ('H_meta_old', old_d), ('H_meta_new', new_d)]:
        raw = dict(phase='post_primary', pre=dict(pre, diagnosis=diagnosis), primary=screen, evidence_ids=[])
        if name.startswith('H_meta'):
            raw['diagnosis_phase'] = 'post_primary'
        shared = api.compress(raw)
        write(audit.batch / (name + '.json'), shared)
        audit.development_packet(name, mother, learn, screen)
    assert audit.errors == []
    forged = deepcopy(shared)
    table = forged['development_evidence']
    if tamper == 'wrong_score':
        table['family_scores']['P1']['two']['successes'] = 1
    elif tamper == 'wrong_hash':
        table['records'][0]['episode_hash'] = digest('invented')
    elif tamper == 'stale_scope':
        table['scope'] = pre['development_evidence']['scope']
    elif tamper == 'scored_absent':
        table['family_scores']['P2'] = {}
    else:
        forged['pre']['diagnosis'] = old_d
    write(audit.batch / 'H_meta_new.json', forged)
    audit.development_packet('H_meta_new', mother, learn, screen)
    assert audit.errors


def intent(audit, role, job, body, response, alter_schema=False, *, response_format=None):
    schema = _format(role, body) if response_format is None else response_format
    if alter_schema:
        del schema['json_schema']['schema']['properties']['checked_facts']
    request = dict(model='synthetic', messages=[{'content': json.dumps(body)}], response_format=schema)
    item = dict(role=role, model_fingerprint='synthetic', policy_hash='policy', request=request)
    key = digest(dict(item, job=f'batch/jobs/{job}/private'))
    public = body.get('public_evidence')
    audit.intents[key] = [dict(item, public_hash=digest(public) if public is not None else None)]
    raw = {'model': 'synthetic', 'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(response)}}]}
    write(audit.root / 'roles/requests' / key / 'response.json', raw)


@pytest.mark.parametrize('alter_schema,alter_quote', [(False, False), (True, False), (False, True)])
def test_physical_schema_and_semantic_reading_are_verified(tmp_path, alter_schema, alter_quote):
    audit = Audit(tmp_path)
    audit.real = audit.development_facts = True
    learn = [row('heat', 'x', 1)]
    facts = build_facts('post_primary', 'mother', {'learning': _learning_counts(learn)}, learn)
    body = {'public_evidence': {'development_evidence': facts, 'evidence_ids': ['pre.diagnosis']}}
    quote = next(iter(quotes(facts).values()))
    response = dict(evidence_ids=['pre.diagnosis'], should_update=False, reason='Keep this strategy.',
                    expected_effect='Preserve results.', target_components=[], checked_facts=[dict(quote)])
    if alter_quote:
        response['checked_facts'][0]['value'] = '0/1'
    intent(audit, 'decide', 'self_decisions/evolver', body, response, alter_schema)
    _wire(audit, 'self_decisions/evolver', 'decide', {'ok': True})
    assert bool(audit.errors) == (alter_schema or alter_quote)


def test_diagnostic_facts_exclude_a_different_executing_program_and_bind_the_actual_response(tmp_path):
    audit = Audit(tmp_path)
    audit.real = audit.development_facts = True
    learn = [dict(row('heat', 'k', 0), program_hash=Program(BASELINE_SOURCE).hash),
             dict(row('heat', 'unrelated', 1), program_hash='other')]
    base = Roles._diagnosis_evidence(BASELINE_SOURCE, {}, learn)
    expected = _diagnosis_facts(base)
    table, source_hash = expected
    assert [r['task_id'] for r in table['records']] == ['k']
    assert table['family_scores']['learning']['heat']['tasks'] == 1
    paired, _ = _diagnosis_facts(base, {'parent': {'evaluation': [row('two', 'p', 1)]}, 'P1': {'valid': False}})
    assert paired['phase'] == 'paired_diagnosis' and set(paired['family_scores']) == {'primary.parent', 'learning'}
    audit._job_binding = lambda *args: None
    # Even a rejected response must have received the correct evidence source.
    body = dict(evidence=dict(base, development_evidence=table), evidence_source_hash='forged')
    intent(audit, 'diagnose', 'pre_review', body, {})
    _diagnosis(audit, 'pre_review', 'observation', {}, {'ok': False}, expected)
    assert any('executing-program receipts' in err for err in audit.errors)
    assert source_hash != 'forged'


@pytest.mark.parametrize('role', ['diagnose', 'reviewer_decide', 'reviewer_revise', 'revise'])
def test_audit_checks_each_role_output_against_its_physical_fact_packet(tmp_path, role):
    audit = Audit(tmp_path)
    audit.real = audit.development_facts = True
    measure = [row('heat', 'a', 0)]
    facts = build_facts('post_primary', 'binding', {'learning': _learning_counts(measure)}, measure)
    quote = next(iter(quotes(facts).values()))
    body = dict(public_evidence=dict(development_evidence=facts, evidence_ids=['pre.diagnosis']))
    response = dict(checked_facts=[dict(quote)])
    if role == 'diagnose':
        body = dict(evidence={'parent': {}, 'development_evidence': facts})
        response.update(findings=[dict(fact_ids=[], evidence_ids=['parent'], judgment='insufficient_evidence',
                                       interpretation='No causal inference from one trial.')])
    elif role == 'reviewer_decide':
        response.update(should_update=False, target_components=[], reason='Keep.', expected_effect='Stable.',
                        evidence_ids=['pre.diagnosis'])
    else:
        response['prompt'] = 'Examine an alternative next time.'
        if role == 'revise':
            response['code_lines'] = ['def propose(evidence, repairing):', '    return {}']
    for valid in [True, False]:
        job = 'synthetic-' + str(valid)
        if not valid:
            response['checked_facts'][0]['id'] = 'another-scope'
        intent(audit, role, job, body, response)
        _wire(audit, job, role, {'ok': True})
        assert bool(audit.errors) != valid

@pytest.mark.parametrize("change", ["none", "extra", "missing", "duplicate", "replace_with_duplicate",
                                    "field_type", "required_order", "static_enum_order", "stale_wire_hash"])
def test_diagnosis_citation_membership_survives_wire_key_sorting(tmp_path, change):
    audit = Audit(tmp_path)
    audit.real = audit.development_facts = True
    learn = [row("heat", "a", 0)]
    facts = build_facts("learning", "mother", {"learning": _learning_counts(learn)}, learn)
    live = {"evidence": {"parent.source": {}, "inquiry.one": {}, "development_evidence": facts}}
    archived = json.loads(json.dumps(live, sort_keys=True))
    physical = _format("diagnose", live)
    root = physical["json_schema"]["schema"]
    props = root["properties"]["findings"]["items"]["properties"]
    enum = props["evidence_ids"]["items"]["enum"]
    assert enum != sorted(archived["evidence"])
    if change == "extra":
        enum.append("private.evidence")
    elif change == "missing":
        enum.pop()
    elif change == "duplicate":
        enum.append(enum[0])
    elif change == "replace_with_duplicate":
        enum[-1] = enum[0]
    elif change == "field_type":
        props["evidence_ids"]["minItems"] = True
    elif change == "required_order":
        root["required"].reverse()
    elif change == "static_enum_order":
        props["judgment"]["enum"].reverse()
    original = digest(physical)
    intent(audit, "diagnose", "pre_review", archived, {}, response_format=physical)
    if change == "stale_wire_hash":
        enum.reverse()
    _wire(audit, "pre_review", "diagnose", {"ok": False})
    assert bool(audit.errors) == (change != "none"), audit.errors
    if change == "stale_wire_hash":
        assert any("Unbound component model request" in error for error in audit.errors)
    else:
        assert digest(physical) == original
