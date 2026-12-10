"""Pre-registered independent retest for a provisional memory winner only."""
import ast
import json
from collections import Counter

from .workflow import _read, digest

VERSION = 'evomemory-v6.2'
RULE = 'risk-v1'
MARGIN_RULE = 'paired-confirm90-margin3-v1'
MARGIN = 3


def paired(left, right):
    net = Counter()
    gains = []
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        if (a['task_id'], a['family']) != (b['task_id'], b['family']):
            raise ValueError('Independent review requires paired task IDs and families')
        net[a['family']] += b['score'] - a['score']
        if b['score'] > a['score']:
            gains.append(i)
    return dict(net), gains


def first_divergence(left, right):
    keys = ('messages', 'request_parameters', 'request_hash', 'model_fingerprint', 'seed', 'task_id')
    for step, (a, b) in enumerate(zip(left, right)):
        if not all(r.get('ok') and all(k in r for k in keys) for r in (a, b)):
            return dict(kind='incomplete', step=step)
        if any(a[k] != b[k] for k in keys):
            return dict(kind='different_request', step=step)
        if (a['answer'], a['finish_reason']) != (b['answer'], b['finish_reason']):
            return dict(kind='matched_request_different_output', step=step, request_hash=a['request_hash'])
    return dict(kind='no_observed_output_divergence', step=min(len(left), len(right)))


def _actor(batch, receipt, row):
    directory = batch.parent / 'native/episodes' / receipt
    transaction = _read(directory / 'complete.json')['result']
    if transaction['row'] != row:
        raise ValueError('Independent review Actor log belongs to a different episode')
    with (directory / transaction['attempt'] / 'actor.jsonl').open() as stream:
        return [r for line in stream if (r := json.loads(line)).get('role') == 'actor']


def _unused_capacity(sources, branches):
    if ast.dump(ast.parse(sources[0])) != ast.dump(ast.parse(sources[1])):
        return False
    capacities = [{family: bank['capacity'] for family, bank in b['memory'].items()} for b in branches]
    if capacities[0].keys() != capacities[1].keys():
        return False
    changed = {fam for fam, cap in capacities[0].items() if capacities[1][fam] != cap}
    for fam in changed:
        limit = min(c[fam] for c in capacities)
        for branch in branches:
            rows = [r for r in branch['rows'] if r['family'] == fam]
            if not rows or any(r['status'] != 'completed' for r in rows):
                return False
            for row in rows:
                metrics = row['evidence']
                if any(type(metrics.get(k)) is not int or metrics[k] >= limit
                       for k in ('stored_tokens_before', 'stored_tokens_after')):
                    return False
    return bool(changed)


def plan_review(batch, parent, provisional, confirmed, sources, blocks, used):
    """Seal trigger evidence before either branch sees a reserve task."""
    if type(used) is not int or not 0 <= used <= len(blocks):
        raise ValueError('Invalid cumulative count of independent review blocks')
    reasons = []
    evidence = {}
    if provisional != parent:
        keys = (parent, provisional)
        branches = [confirmed[k] for k in keys]
        left, right = (b['rows'] for b in branches)
        net, gains = paired(left, right)
        evidence['family_net'] = net
        if any(value <= -2 for value in net.values()):
            reasons.append('family_loses_at_least_two')
        if sum(net.values()) == 1:
            ids = [_read(batch/'jobs/revalidation'/k/'private/branch-complete.json')['receipts'] for k in keys]
            if any(len(items) != len(left) for items in ids):
                raise ValueError('Incomplete comparison execution receipts')
            divergences = {left[i]['task_id']: first_divergence(
                _actor(batch, ids[0][i], left[i]), _actor(batch, ids[1][i], right[i])) for i in gains}
            evidence['gain_inputs'] = divergences
            if divergences and all(d['kind'] == 'matched_request_different_output' for d in divergences.values()):
                reasons.append('matched_requests_through_first_divergence_on_all_gains')
            if _unused_capacity([sources[k] for k in keys], branches):
                reasons.append('capacity_only_change_below_both_limits')
    block = used if reasons and used < len(blocks) else None
    return dict(rule=RULE, parent=parent, provisional=provisional, used_before=used,
                block=block, panel_hash=digest(blocks[block]) if block is not None else None,
                reasons=reasons, evidence=evidence)


def resolve(plan, scores):
    parent, child = plan['parent'], plan['provisional']
    expected = {parent, child} if plan['block'] is not None else set()
    if set(scores) != expected:
        raise ValueError('Independent review scores differ from prelocked pair')
    if plan['rule'] == MARGIN_RULE:
        margin = plan['evidence']['first_margin']
        if scores:
            margin += scores[child] - scores[parent]
        return child if margin is not None and margin > MARGIN else parent
    if not plan['reasons']:
        return child
    return child if scores and scores[child] > scores[parent] else parent


def plan_margin_review(locked, scores, blocks, used, index):
    """Precommit a round's fresh 90-task panel for close first confirmations."""
    parent, challenger = locked['parent'], locked['challenger']
    margin = scores[challenger] - scores[parent] if challenger is not None else None
    if not 0 <= used <= index < len(blocks):
        raise ValueError('Invalid round or cumulative count of paired confirmations')
    block = index if margin is not None and abs(margin) <= MARGIN else None
    return dict(rule=MARGIN_RULE, parent=parent, provisional=challenger or parent,
                used_before=used, block=block,
                panel_hash=digest(blocks[block]) if block is not None else None,
                reasons=['first_confirmation_within_three'] if block is not None else [],
                evidence=dict(first_margin=margin))
