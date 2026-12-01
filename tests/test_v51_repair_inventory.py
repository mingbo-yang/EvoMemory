"""Synthetic journal and retry accounting for resource repairs across both screening phases."""
from copy import deepcopy
import json

from rsi_paired.audit import Audit
from rsi_paired.v51_repair_audit import verify_repair_inventory
from rsi_paired.workflow import digest


def synthetic(tmp_path):
    audit = Audit(tmp_path)
    audit.real = True
    audit.variable_storage = True
    job = 'storage_repairs/ab/2'
    check = 'storage_checks/ab/2'
    for name in [job, check]:
        p = audit.batch/'jobs'/name
        p.mkdir(parents=True)
        (p/'result.json').write_text(json.dumps({'request_hash': digest({'slot': 'P1'})}))
        audit._job_binding(name, {'slot': 'P1'})
    wire = dict(role='propose', policy_hash='p', model_fingerprint='m',
                request={'messages': []}, job=f'batch/jobs/{job}/private')
    key = digest(wire)
    sent = dict(wire, public_hash='e', requested_at=10)
    audit.intents = {key: [sent, dict(sent, requested_at=11)]}
    folder = tmp_path/'roles/requests'/key
    folder.mkdir(parents=True)
    (folder/'response.json').write_text(json.dumps(dict(usage=dict(prompt_tokens=12, completion_tokens=7))))
    costs = tmp_path/'roles/role_costs.jsonl'
    costs.write_text(json.dumps(dict(request_key=key, role='propose', status='infrastructure_pending'))+'\n'
                     + json.dumps(dict(request_key=key, role='propose', status='received',
                                       prompt_tokens=12, completion_tokens=7))+'\n')
    return audit, sent, key


def test_valid_retry_and_ambiguous_attempt(tmp_path):
    audit, _, key = synthetic(tmp_path)
    verify_repair_inventory(audit, 'paired_complete')
    assert audit.errors == []
    assert audit.report['costs']['storage_corrections'] == dict(intents=2, cost_rows=2, missing_cost_rows=0)
    # Service interrupted between intent and cost receipt. The intent survives across restart.
    audit.intents[key].append(dict(audit.intents[key][0], requested_at=9))
    verify_repair_inventory(audit, 'paired_complete')
    assert audit.errors == []
    assert audit.report['costs']['storage_corrections']['missing_cost_rows'] == 1


def test_candidate_costs_are_separate_by_branch_and_kind(tmp_path):
    audit, template, _ = synthetic(tmp_path)
    audit.branch_storage_repair = True
    jobs = [('O', 'plans/O/0', 'plan_group', 10),
            ('N', 'proposals/N2/initial/0', 'propose', 20),
            ('O', 'storage_repairs/O-ab/1', 'propose', 30),
            ('N', 'storage_repairs/N-ab/1', 'propose', 40)]
    cost_file = tmp_path / 'roles/role_costs.jsonl'
    for branch, job, role, prompt_tokens in jobs:
        if job.startswith('storage_repairs/'):
            folder = audit.batch / 'jobs' / job
            folder.mkdir(parents=True)
            (folder / 'result.json').write_text(json.dumps({'request_hash': digest(branch)}))
            audit._job_binding(job, branch)
        wire = dict(role=role, job=f'batch/jobs/{job}/private', request=template['request'],
                    model_fingerprint=template['model_fingerprint'], policy_hash=template['policy_hash'])
        key = digest(wire)
        audit.intents[key] = [dict(wire, public_hash='e')]
        response = tmp_path / 'roles/requests' / key / 'response.json'
        response.parent.mkdir()
        usage = dict(prompt_tokens=prompt_tokens, completion_tokens=3)
        response.write_text(json.dumps(dict(usage=usage)))
        with cost_file.open('a') as stream:
            stream.write(json.dumps(dict(request_key=key, role=role, status='received', **usage)) + '\n')
    verify_repair_inventory(audit, 'paired_complete')
    assert audit.errors == []
    rows = audit.report['costs']['candidate_branches']
    assert rows['O']['generation']['prompt_tokens'] == 10 and rows['O']['storage_repair']['prompt_tokens'] == 30
    assert rows['N']['generation']['prompt_tokens'] == 20 and rows['N']['storage_repair']['prompt_tokens'] == 40
    assert all(item['requests'] == item['intents'] == 1 for branch in ('O', 'N') for item in rows[branch].values())


def test_reject_stray_checks_and_retry_mutations(tmp_path):
    audit, sent, key = synthetic(tmp_path)
    (audit.batch/'jobs/storage_checks/ab/3').mkdir()
    audit.intents[key][1] = dict(deepcopy(sent), request={'messages':['tampered']})
    verify_repair_inventory(audit, 'paired_complete')
    assert any('Unexpected directory' in x for x in audit.errors)
    assert any('retry changed' in x for x in audit.errors)


def test_model_transport_retry_preserves_prompt_and_bills_each_send(tmp_path):
    import pytest
    from phase1_codegen.program import BASELINE_SOURCE
    from rsi_paired.panel import V51_FORMAL
    from rsi_paired.roles import INITIAL_STRATEGY
    from rsi_paired.v5_audit import _verify_send
    from rsi_paired.workflow import InfrastructurePending, _Journal
    from tests.test_rsi_coevolution_roles import roles

    failed = False
    def transport(role, request):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError('synthetic dropped response')
        return {'source': BASELINE_SOURCE}

    model, sends = roles(tmp_path, transport)
    model.protocol = V51_FORMAL
    model.v5_enabled = True
    j = _Journal(tmp_path/'batch', model, 2)
    name = 'storage_repairs/failed-source/2'
    packet = {'evidence_ids': ['pre.diagnosis']}
    hypothesis = dict(evidence_ids=['pre.diagnosis'], change='Condense the record.', expected_behavior='Bound size.')
    def generate():
        return model.propose_hypothesis(INITIAL_STRATEGY, BASELINE_SOURCE, packet, 711, BASELINE_SOURCE,
                                        'Stored tokens exceeded.', 0, hypothesis)
    with pytest.raises(InfrastructurePending):
        j.job(name, 711, generate)
    reply = j.job(name, 711, generate)
    assert len(sends) == 2 and sends[0] == sends[1] and reply == j.job(name, 711, generate)
    (tmp_path/'runtime.json').write_text('{}')
    audit = Audit(tmp_path)
    audit.variable_storage = True
    audit.costs_and_wire()
    audit._job_binding(name, 711)
    _verify_send(audit, name, 'propose', audit.outcome(name), digest(INITIAL_STRATEGY), packet,
                 BASELINE_SOURCE, BASELINE_SOURCE, 'Stored tokens exceeded.', 711,
                 dict(slot_index=1, duplicate=None, hypothesis=hypothesis))
    verify_repair_inventory(audit, 'paired_complete')
    assert audit.errors == []
    assert audit.report['costs']['storage_corrections'] == dict(intents=2, cost_rows=2, missing_cost_rows=0)
