"""The next round's actual role messages must contain the same bounded, grounded history."""
from collections import Counter
from copy import deepcopy
import json

import pytest

from evomem.common import dumps, read, write
from phase1_codegen.program import BASELINE_SOURCE
from rsi_paired.coevolution_roles import INITIAL_REVIEWER
from rsi_paired.roles import INITIAL_STRATEGY
from rsi_paired.v6_experience import round_experience, select
from rsi_paired.workflow import digest
from tests.test_rsi_roles import Tokens
from tests.test_v6_roles import diagnose, fixture, plan, row


def experience_fixture(root):
    mother = 'def store():\n    return 1'
    initial = 'def store():\n    return 10'
    final = 'def store():\n    return 7'
    hypothesis = dict(change='Count goal matches before deduplication.', expected_behavior='Lower duplicate count.',
                      evidence_ids=['inquiry.cool.failure'])
    receipt = dict(hypothesis=hypothesis, source_hash=digest(final), valid=True,
                   syntax_repairs=1, duplicate=None, error=None,
                   resource_repair=dict(generation='corrected', attempts=[{'index': 2}]))
    failed = dict(receipt, source_hash=None, valid=False, error='bad syntax', resource_repair=None)
    group = dict(hypotheses=[hypothesis, hypothesis])
    write(root / 'v6_proposals.json', dict(branches={'old': dict(slots={'O1': receipt, 'O2': failed}, group=group)}))
    write(root / 'slots/O1.json', {'source': initial})
    write(root / 'jobs/storage_repairs/O-xxx/2/result.json', {'outcome': dict(ok=True, value={'source': final})})
    parent = [row(1, score=0), row(2)]
    trial = [row(1), row(2)]
    meta = dict(round=1, proposal_groups={'old': group}, screen={'p': parent, 'o': trial}, confirm={'p': parent},
                mechanisms={'p': dict(labels=['parent'], source_hash=digest(mother)),
                            'o': dict(labels=['O1'], source_hash=digest(final))},
                decision={'selected': 'p'}, shortlist={'parent': 'p'}, retained_branch='old')
    write(root / 'feedback.json', meta)
    return round_experience(root, mother, meta)


def test_final_source_scores_failures_and_bound_provenance(tmp_path):
    bundle = experience_fixture(tmp_path)
    stored, invalid = bundle['records'].values()
    assert stored['admission']['resource_repair'] == 'corrected'
    assert any('7' in line and line.startswith('+') for line in stored['actual_edit']['partial_code'])
    assert stored['screen'] == dict(tasks=2, successes=2, wins_vs_parent=1, losses_vs_parent=0,
                                    changed_families=['cool'])
    assert stored['confirm'] is None and stored['selected_mechanism'] is False
    assert invalid['actual_edit'] is invalid['screen'] is None and invalid['admission']['valid'] is False
    with pytest.raises(ValueError, match='not bound'):
        select([bundle], [dict(round=1, feedback_hash='unrelated')], BASELINE_SOURCE, {}, Tokens())


def test_wrong_repaired_source_cannot_be_published_as_measured(tmp_path):
    experience_fixture(tmp_path)
    write(tmp_path / 'jobs/storage_repairs/O-xxx/2/result.json', {'outcome': dict(ok=True, value={'source': 'changed'})})
    with pytest.raises(ValueError, match='verify the final source'):
        round_experience(tmp_path, 'def store():\n    return 1', read(tmp_path / 'feedback.json'))


def test_cap_and_stable_selection_across_restarts(tmp_path):
    base = experience_fixture(tmp_path)
    bundles = [dict(base, round=i + 1, feedback_hash=digest(i)) for i in range(8)]
    history = [{k: r[k] for k in ('round', 'feedback_hash')} for r in bundles]
    observed = {'cool': dict(tasks=5, successes=0)}
    tokens = Tokens()
    selected = select(bundles, history, BASELINE_SOURCE, observed, tokens)
    assert len(selected) == 4 and tokens.count(dumps(selected)) <= 3072
    assert selected == select(deepcopy(bundles), history, BASELINE_SOURCE, observed, tokens)
    assert 'experience.r8.O1' in selected
    class Bytes:
        count = staticmethod(lambda text: len(text.encode()))
    limited = select(bundles, history, BASELINE_SOURCE, observed, Bytes())
    assert 0 < len(limited) < 4 and Bytes.count(dumps(limited)) <= 3072


def test_shared_experience_reaches_diagnose_plan_and_propose(tmp_path):
    bundle = experience_fixture(tmp_path / 'prior')
    history = [{k: bundle[k] for k in ('round', 'feedback_hash')}]
    roles = dict(reviewer=INITIAL_REVIEWER, evolver=INITIAL_STRATEGY)
    new = dict(roles, reviewer=dict(INITIAL_REVIEWER, prompt='Use the available evidence.'))
    reference = 'experience.r1.O1'
    def reply(role, request):
        body = json.loads(request['messages'][-1]['content'])
        if role == 'rsi_diagnose':
            finding = diagnose(body)
            finding['findings'][0]['evidence_ids'] = [reference]
            return finding
        if role == 'rsi_plan_group':
            value = plan(BASELINE_SOURCE)
            value['hypotheses'][0]['evidence_ids'] = [reference]
            value['hypotheses'].append(dict(value['hypotheses'][0], change='Use a smaller intervention.'))
            return value
        assert role == 'rsi_propose'
        return dict(source=BASELINE_SOURCE)

    adapter, journal, _, calls = fixture(tmp_path / 'current', reply)
    adapter.api.config['inquiry_mode'] = ['explore']
    adapter.generate_groups(journal, roles_by_branch={'old': roles, 'pending': new}, mother_source=BASELINE_SOURCE,
                            mother_memory={}, evidence=dict(history=history, experience_rounds=[bundle]), seed=11, ledger=[])
    counts = Counter()
    for request in calls:
        role = request['response_format']['json_schema']['name']
        counts[role] += 1
        body = json.loads(request['messages'][-1]['content'])
        view = body['evidence'] if role == 'rsi_diagnose' else body['public_evidence']
        evidence = view.get('observations', view.get('inquiry', view))
        assert evidence[reference] == dict(bundle['records']['O1'], feedback_hash=bundle['feedback_hash'])
        if role != 'rsi_diagnose':
            assert reference in view['evidence_ids']
    assert counts == dict(rsi_diagnose=2, rsi_plan_group=2, rsi_propose=2)
