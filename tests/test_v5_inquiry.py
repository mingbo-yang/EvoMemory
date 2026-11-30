"""Synthetic evidence for a bounded inquiry after repeated empty proposals."""
import json

from rsi_paired.v5_inquiry import exploration_view, learning_cases, reconsideration, recheck_receipt


def row(task, score, goal, family='heat'):
    return {'task_id': task, 'family': family, 'episode_hash': task, 'status': 'completed', 'score': score,
            'evidence': {'goal': goal, 'last_action': 'terminal action', 'last_observation': 'native feedback',
                         'review_witness': {'transitions': [{'step': 3, 'delivery': {'request_hash': task}},
                                                           {'step': 29}]}}}


def test_shared_cases_keep_native_terminal_feedback_and_separate_delivery():
    failed = row('fail', 0, 'warm mug')
    matched = row('match', 1, 'warm mug')
    unrelated = row('other', 1, 'warm potato')
    cases = learning_cases([failed, matched, unrelated])
    failure = cases['inquiry.heat.failure']
    assert failure['terminal_feedback'] == 'native feedback'
    assert failure['observed_delivery']['step'] == 3
    assert cases['inquiry.heat.success']['task_id'] == 'match'


def test_empty_plans_trigger_role_recheck_only_with_recurrent_failures():
    empty = {'status': 'retained', 'hypotheses': []}
    history = [{'proposal_groups': {'P': empty}}]
    ledger = [row('before', 0, 'a'), row('now', 0, 'b')]
    receipt = recheck_receipt(history, ledger, 1, empty)
    assert receipt['consecutive_empty_plans'] == 2
    assert receipt['recurring_family_failures'] == {'heat': [1, 1]}
    assert receipt['recheck_due']
    assert not recheck_receipt(history, ledger, 1)['recheck_due']
    assert not recheck_receipt(history, [ledger[0], row('now', 1, 'b')], 1, empty)['recheck_due']
    assert not recheck_receipt(history, ledger, 1, {'status': 'invalid_plan', 'hypotheses': []})['recheck_due']


def test_longest_written_records_preserve_outcome_provenance_in_the_shared_view():
    ledger = [row('long', 0, 'a'), row('short', 0, 'b'), row('success', 1, 'c')]
    entries = [{'id': 'long', 'experience': 'more detail and an incomplete end'},
               {'id': 'short', 'experience': 'short'},
               {'id': 'success', 'experience': 'done'}]
    memory = {'heat': {'state_wire': json.dumps({'episodes': entries})}}
    samples = learning_cases(ledger, memory)['inquiry.heat.stored']
    assert {r['verified_score']: r['task_id'] for r in samples} == {0: 'long', 1: 'success'}



def test_supported_observation_allows_one_targeted_reconsideration():
    finding = {'judgment': 'supported_defect', 'evidence_ids': ['inquiry.heat.stored']}
    packet = {'phase': 'primary', 'inquiry': {'inquiry.heat.stored': []},
              'diagnosis': {'findings': [finding]}}
    assert 'inquiry.heat.stored' in reconsideration(packet, {'hypotheses': []})
    assert reconsideration(packet, {'hypotheses': [{}]}) is None
    finding['judgment'] = 'insufficient_evidence'
    assert reconsideration(packet, {'hypotheses': []}) is None

def test_exploration_packet_retains_uncertain_findings_and_independent_observations():
    finding = {'judgment': 'insufficient_evidence', 'evidence_ids': ['learning.heat']}
    pre = {'phase': 'primary', 'evidence_ids': ['pre.diagnosis', 'inquiry.heat.failure', 'pre.recent_learning'],
           'diagnosis': {'findings': [finding]}, 'inquiry': {'inquiry.heat.failure': {'score': 0}},
           'recent_learning': ['complete sealed learning table']}
    view = exploration_view(pre)
    assert view['observations']['pre.diagnosis']['findings'] == [finding]
    assert view['observations']['inquiry.heat.failure'] == {'score': 0}
    assert set(view['evidence_ids']) == set(view['observations'])
    assert 'pre.recent_learning' not in view['evidence_ids']

    meta = {'phase': 'post_primary', 'pre': pre, 'evidence_ids': ['pre.diagnosis', 'inquiry.heat.failure',
            'mixed.family_outcomes'], 'mixed.family_outcomes': {'P1': {'heat': {'gained': 2}}}}
    assert exploration_view(meta)['observations']['mixed.family_outcomes'] == meta['mixed.family_outcomes']
