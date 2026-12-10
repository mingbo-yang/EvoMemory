"""Preregister fresh ALFWorld bootstrap and paired online evaluation batches for v6."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import re
from zipfile import ZipFile

from evomem.common import digest, file_hash, read
from scripts.prepare_assets import GAME_SHA
from .coevolution_panel import validate_coevolution_manifest, validate_registered_task
from .mixed_panel import VAL_SPLITS, _catalogue, _check_order, _interleave, final_quotas
from .panel import (COEVOLUTION_MIXED_10X60_PROTOCOL, MIXED_FAMILIES, V5_FORMAL_PROTOCOLS,
                    V6_PROTOCOL, _spread_groups, _task, save_registration)

from .workflow import _seed
from . import v6_independent

FORMAL_QUOTAS = dict(bootstrap=10, screen=10, confirm=15)
FORMAL_ROUNDS = 10
MARGIN_REVIEW_QUOTAS = dict(clean=19, cool=18, heat=15, light=2, simple=18, two=18)


def _scope(rounds, quotas):
    if type(rounds) is not int or rounds < 2:
        raise ValueError('v6 requires at least two registered rounds')
    if (set(quotas) != set(FORMAL_QUOTAS)
            or any(type(v) is not int or v < 1 for v in quotas.values())):
        raise ValueError('Each v6 phase needs a positive integer per-family quota')
    return 'formal' if rounds == FORMAL_ROUNDS and quotas == FORMAL_QUOTAS else 'engineering'


def _batch_labels(rounds):
    return ['bootstrap'] + [f'{i}/{phase}' for i in range(1, rounds + 1) for phase in ('screen', 'confirm')]


def _pack_tight_batches(grouped, order, sizes, family):
    """Resolve near-capacity quotas exactly using counts of equal-sized groups."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    by_width = defaultdict(list)
    for group in order:
        by_width[min(len(grouped[group]), max(sizes))].append(group)
    widths = sorted(by_width)
    assignments = [(i, width) for i in range(len(sizes)) for width in widths]
    matrix = np.zeros((len(sizes) + len(widths), len(assignments)))
    for col, (i, width) in enumerate(assignments):
        matrix[i, col] = width
        matrix[len(sizes) + widths.index(width), col] = 1
    lower = [*sizes, *([0] * len(widths))]
    upper = [*([np.inf] * len(sizes)), *(len(by_width[w]) for w in widths)]
    ones = np.ones(len(assignments))
    solution = milp(ones, integrality=ones, bounds=Bounds(0, np.inf),
                    constraints=LinearConstraint(matrix, lower, upper))
    if not solution.success:
        raise ValueError(f'{family} cannot fill the requested group-disjoint batches: {solution.message}')
    bins = [[] for _ in sizes]
    for count, (i, width) in zip(solution.x, assignments):
        for _ in range(round(count)):
            bins[i].extend(grouped[by_width[width].pop()])
    return bins


def _allocate(rows, sizes, seed, family):
    """Assign each group to one batch, spreading distinct groups across the requested quotas."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[0]].append(row)
    needed = sum(sizes)
    if len(rows) < needed or len(grouped) < len(sizes):
        raise ValueError(f'{family} has {len(rows)} eligible games in {len(grouped)} groups for '
                         f'{needed} games across {len(sizes)} batches')

    # When enough groups exist, sample a single trial from each selected group.
    # Otherwise distribute higher-capacity groups first to balance trial supply.
    cap = 1 if len(grouped) >= needed else max(sizes)
    groups = sorted(grouped, key=lambda g: (-min(len(grouped[g]), cap), digest([seed, 'v6/group', g])))
    bins = [[] for _ in sizes]
    group_counts = [0] * len(sizes)
    for group in groups:
        seats = [i for i, size in enumerate(sizes) if group_counts[i] < size]
        if not seats:
            break
        trials = grouped[group][:cap]
        i = min(seats, key=lambda j: (len(bins[j]) / sizes[j],
                                      max(0, len(trials) + len(bins[j]) - sizes[j]), j))
        bins[i].extend(trials)
        group_counts[i] += 1

    if any(len(batch) < size for batch, size in zip(bins, sizes)):
        bins = _pack_tight_batches(grouped, groups, sizes, family)
    return [_spread_groups(batch)[:size] for batch, size in zip(bins, sizes)]


def _allocate_with_review(rows, sizes, seed, family, per_block):
    """Reserve one trial per group, respecting capacity for the original schedule."""
    from bisect import bisect_left
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[0]].append(row)
    order = sorted(grouped, key=lambda group: digest([seed, 'independent-review', group]))
    count = 4 * per_block
    remaining_budget = len(rows) - sum(sizes)
    widths = sorted(len(values) for values in grouped.values())
    selected = []
    for group in order:
        if len(selected) == count:
            break
        width = len(grouped[group])
        widths.pop(bisect_left(widths, width))
        still_needed = count - len(selected) - 1
        if len(widths) >= still_needed and width + sum(widths[:still_needed]) <= remaining_budget:
            selected.append(group)
            remaining_budget -= width
    if len(selected) != count:
        raise ValueError(f'{family} cannot supply independent review groups alongside the original schedule')
    def allocate(groups):
        taken = set(groups)
        main = _allocate([row for row in rows if row[0] not in taken], sizes, seed, family)
        reserve = [min(grouped[group], key=lambda row: digest([seed, 'review-trial', row[1]])) for group in groups]
        return main + [reserve[i:i+per_block] for i in range(0, count, per_block)]
    try:
        return allocate(selected)
    except ValueError:
        # Raw capacity can suffice while complete groups still cannot fill all original batches.
        # Taking the smallest available groups maximizes the capacity left for that packing.
        best = sorted(order, key=lambda group: len(grouped[group]))[:count]
        return allocate(best)


def build_manifest(games_path, metadata_path, holdout_registration, *, seed=42, rounds=FORMAL_ROUNDS,
                   bootstrap_per_family=10, screen_per_family=10, confirm_per_family=15,
                   excluded_groups=(), excluded_content=(), independent_review=False):
    """Use archived task identities from a previous formal mixed registration to reserve both holdouts."""
    quotas = dict(bootstrap=bootstrap_per_family, screen=screen_per_family, confirm=confirm_per_family)
    scope = _scope(rounds, quotas)
    if type(seed) is not int:
        raise ValueError('The v6 registration seed must be an integer')
    if holdout_registration['protocol'] not in (COEVOLUTION_MIXED_10X60_PROTOCOL, *V5_FORMAL_PROTOCOLS):
        raise ValueError('Expected a formal six-family ALFWorld holdout registration')
    validate_coevolution_manifest(holdout_registration)
    if (file_hash(games_path), file_hash(metadata_path)) != (
            holdout_registration['games_sha256'], holdout_registration['metadata_sha256']):
        raise ValueError('The ALFWorld archives differ from the formal holdout registration')

    selection = deepcopy(holdout_registration['selection'])
    final = deepcopy(holdout_registration['final'])
    exclusions = dict(groups=sorted(set(excluded_groups)), game_sha256=sorted(set(excluded_content)))
    reserved_groups = {t['group_id'] for t in selection + final}.union(exclusions['groups'])
    reserved_content = {t['game_sha256'] for t in selection + final}.union(exclusions['game_sha256'])
    labels = _batch_labels(rounds)
    sizes = [quotas[label.split('/')[-1]] for label in labels]
    review_labels = [f'independent/{i}' for i in range(4)] if independent_review else []
    per_block = 4 if scope == 'formal' else 1
    panels = {label: {} for label in labels + review_labels}
    capacities = {}
    with ZipFile(games_path) as games, ZipFile(metadata_path) as metadata:
        catalog = _catalogue(games, metadata, seed)
        for family in MIXED_FAMILIES:
            rows = [row for row in catalog[family]['train']
                    if row[0] not in reserved_groups and row[2] not in reserved_content]
            capacities[family] = dict(eligible_train_games=len(rows), eligible_train_groups=len({r[0] for r in rows}))
            selected = (_allocate_with_review(rows, sizes, seed, family, per_block) if independent_review
                        else _allocate(rows, sizes, seed, family))
            for label, batch in zip(labels + review_labels, selected, strict=True):
                panels[label][family] = [_task(member, sha, family, metadata, seed) for _, member, sha in batch]

    tasks = {label: _interleave(panels[label], seed, label) for label in panels}
    plan = dict(protocol=V6_PROTOCOL, scope=scope, family='mixed', families=list(MIXED_FAMILIES), seed=seed,
                games_sha256=GAME_SHA, metadata_sha256=holdout_registration['metadata_sha256'],
                holdout_registration_hash=digest(holdout_registration), holdout_seed=holdout_registration['seed'],
                holdout_hash=digest([selection, final]), quotas_per_family=quotas, capacities=capacities,
                development_exclusions=exclusions,
                bootstrap=tasks['bootstrap'],
                rounds=[{phase: tasks[f'{i}/{phase}'] for phase in ('screen', 'confirm')}
                        for i in range(1, rounds + 1)], selection=selection, final=final)
    if independent_review:
        return with_independent_review(plan, [tasks[label] for label in review_labels])
    validate_manifest(plan)
    return plan


def development_batches(plan):
    yield plan['bootstrap']
    for batch in plan['rounds']:
        if not isinstance(batch, dict) or set(batch) != {'screen', 'confirm'}:
            raise ValueError('Every v6 round needs screen and confirm panels')
        yield batch['screen']
        yield batch['confirm']


def _stage_batches(plan):
    yield 0, 'bootstrap', plan['bootstrap']
    for index, batch in enumerate(plan['rounds']):
        yield index, 'screen', batch['screen']
        yield index, 'revalidation', batch['confirm']


def register_test134(original, frozen):
    """Bind an external frozen table to the *same* validated v6 development episodes."""
    validate_manifest(original)
    if ('fixed_test134' in original or frozen.get('environment') != 'alfworld'
            or frozen.get('kind') != 'formal' or frozen.get('evaluation_protocol') != 'baseline-test134-v1'
            or any(original[key] != frozen.get(key) for key in ('games_sha256', 'metadata_sha256'))
            or original['holdout_seed'] != frozen.get('seed')):
        raise ValueError('Expected an original v6 panel and matching formal ALFWorld baseline table')
    final = frozen['evaluation']
    seeds = frozen['actor_seeds']
    ids = [task['id'] for task in final]
    if len(ids) != 134 or len(set(ids)) != 134 or set(seeds) != set(ids):
        raise ValueError('Expected 134 distinct frozen games and exactly one Actor seed per game')
    plan = deepcopy(original)
    for index, stage, tasks in _stage_batches(plan):
        round_seed = _seed(plan['seed'], 'v6', index)
        for task in tasks:
            task['actor_seed'] = _seed(round_seed, stage, task['id'])
    for i, tasks in enumerate(_review_blocks(plan)):
        review_seed = _seed(plan['seed'], 'review-block', i)
        for task in tasks:
            task['actor_seed'] = _seed(review_seed, 'independent', task['id'])
    plan['selection'] = []
    plan['final'] = [dict(t, actor_seed=seeds[t['id']]) for t in final]
    plan['fixed_test134'] = dict(source_hash=digest(frozen), original_panel_hash=digest(original),
                                 evaluation_hash=digest(final), seed_hash=digest(seeds))
    plan['holdout_hash'] = digest([plan['selection'], plan['final']])
    validate_manifest(plan)
    return plan


def with_independent_review(plan, blocks, *, rule=v6_independent.RULE):
    """Version a schedule and precommit fresh, ordered train-only review panels."""
    updated = dict(plan, implementation_version=v6_independent.VERSION,
                   independent_review=dict(rule=rule, blocks=blocks))
    validate_manifest(updated)
    return updated


def _review_blocks(plan):
    version = plan.get('implementation_version')
    if 'independent_review' not in plan and version in (None, 'evomemory-v6.1'):
        return []
    review = plan.get('independent_review')
    if version != v6_independent.VERSION or not isinstance(review, dict) or set(review) != {'rule', 'blocks'}:
        raise ValueError('Unknown or missing independent review policy')
    blocks = review['blocks']
    if review['rule'] == v6_independent.MARGIN_RULE:
        if plan['scope'] != 'formal' or not isinstance(blocks, list) or len(blocks) != FORMAL_ROUNDS:
            raise ValueError('Expected ten registered 90-task confirmation blocks')
        if 'environment' in plan:
            quotas = [Counter(t['family'] for t in round_['confirm']) for round_ in plan['rounds']]
        else:
            if 'fixed_test134' not in plan:
                raise ValueError('Expected the frozen ALFWorld evaluation registration')
            quotas = [MARGIN_REVIEW_QUOTAS] * FORMAL_ROUNDS
        if (len(quotas) != len(blocks)
                or any(not isinstance(block, list) or len(block) != 90
                       or Counter(t['family'] for t in block) != quota
                       for block, quota in zip(blocks, quotas))):
            raise ValueError('Independent confirmation task counts or family quotas changed')
        return blocks
    if review['rule'] != v6_independent.RULE:
        raise ValueError('Unknown independent review policy')
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 4:
        raise ValueError('Expected one to four preregistered independent review blocks')
    formal = plan['scope'] == 'formal'
    size = 24 if formal else len(plan['families'])
    if (formal and len(blocks) != 4) or any(
            not isinstance(b, list) or len(b) != size or
            Counter(t['family'] for t in b) != dict.fromkeys(plan['families'], size // len(plan['families']))
            for b in blocks):
        raise ValueError('Independent review block sizes or family quotas changed')
    return blocks


def _validate_interactive_reserve(plan, blocks):
    from .v6_environment_panel import _task
    env = plan['environment']
    def key(t, final):
        return _task(env, t, t['actor_seed'], final, plan['goal_count'])
    seen_ids = set()
    content = set()
    batches = [*development_batches(plan), plan['final']]
    for i, batch in enumerate(batches):
        for t in batch:
            _, normalized = key(t, i == len(batches)-1 and plan['scope'] == 'formal')
            seen_ids.add(t['id'])
            content.add(normalized)
    margin_review = plan['independent_review']['rule'] == v6_independent.MARGIN_RULE
    for index, block in enumerate(blocks):
        for t in block:
            envelope, normalized = key(t, False)
            if envelope != t or t['id'] in seen_ids or normalized in content:
                raise ValueError('Independent review task altered or overlaps a registered ID or public input')
            if margin_review:
                block_seed = _seed(plan['seed'], 'review-block', index)
                if t['actor_seed'] != _seed(block_seed, 'independent', t['id']):
                    raise ValueError('Independent review Actor seed differs from its registered block')
            seen_ids.add(t['id'])
            content.add(normalized)


def validate_manifest(plan):
    blocks = _review_blocks(plan)
    if 'environment' in plan:
        from .v6_environment_panel import validate_manifest as validate_interactive_manifest
        validate_interactive_manifest(plan)
        if blocks:
            _validate_interactive_reserve(plan, blocks)
        return
    quotas, rounds = plan['quotas_per_family'], plan['rounds']
    if not isinstance(rounds, list) or plan['scope'] != _scope(len(rounds), quotas):
        raise ValueError('Invalid v6 scope or round table')
    if (plan['protocol'] != V6_PROTOCOL or plan['family'] != 'mixed' or plan['families'] != list(MIXED_FAMILIES)
            or type(plan['seed']) is not int or type(plan['holdout_seed']) is not int
            or plan['games_sha256'] != GAME_SHA or set(plan['capacities']) != set(MIXED_FAMILIES)
            or any(not re.fullmatch(r'[0-9a-f]{64}', plan[k]) for k in ('metadata_sha256', 'holdout_registration_hash'))
            or plan['holdout_hash'] != digest([plan['selection'], plan['final']])):
        raise ValueError('Invalid v6 registration identity or holdout hash')

    groups_seen = set()
    identities = {k: set() for k in ('id', 'archive_member', 'game_sha256')}

    def check_batch(tasks, label, quota, seed, splits, reserved_groups=None):
        if not isinstance(tasks, list) or (quota is not None and Counter(t['family'] for t in tasks) != quota):
            raise ValueError(f'Invalid per-family quotas for {label}')
        if quota is not None:
            _check_order(tasks, seed, label)
        if reserved_groups is None:
            reserved_groups = groups_seen
        groups = {t['group_id'] for t in tasks}
        if reserved_groups & groups:
            raise ValueError(f'ALFWorld group reused across batches at {label}')
        reserved_groups.update(groups)
        for task in tasks:
            validate_registered_task(task, seed, task['family'], splits)
            for field, used in identities.items():
                if task[field] in used:
                    raise ValueError(f'Repeated {field} at {label}')
                used.add(task[field])

    holdout_seed = plan['holdout_seed']
    if 'fixed_test134' in plan:
        binding = plan['fixed_test134']
        final = plan['final']
        if (plan['selection'] != [] or len(final) != 134 or not isinstance(binding, dict)
                or set(binding) != {'source_hash', 'original_panel_hash', 'evaluation_hash', 'seed_hash'}
                or any(not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v) for v in binding.values())
                or any(type(t.get('actor_seed')) is not int or not 0 <= t['actor_seed'] < 2**31 for t in final)
                or digest([{k: v for k, v in t.items() if k != 'actor_seed'} for t in final]) != binding['evaluation_hash']
                or digest({t['id']: t['actor_seed'] for t in final}) != binding['seed_hash']):
            raise ValueError('Invalid baseline test134 task, order or Actor seed binding')
        check_batch(final, 'final', None, holdout_seed, {'valid_unseen'})
        for index, stage, tasks in _stage_batches(plan):
            round_seed = _seed(plan['seed'], 'v6', index)
            if any(type(t.get('actor_seed')) is not int or t['actor_seed'] != _seed(round_seed, stage, t['id'])
                   for t in tasks):
                raise ValueError('Development Actor seed differs from original v6 stage and task')
    else:
        check_batch(plan['selection'], 'selection', dict.fromkeys(MIXED_FAMILIES, 5), holdout_seed, VAL_SPLITS)
        check_batch(plan['final'], 'final', final_quotas(holdout_seed), holdout_seed, VAL_SPLITS)
    exclusions = plan['development_exclusions']
    for key in ('groups', 'game_sha256'):
        values = exclusions[key]
        if values != sorted(set(values)) or any(not isinstance(v, str) or not v for v in values):
            raise ValueError('Invalid development exclusions')
    if any(not re.fullmatch(r'[0-9a-f]{64}', v) for v in exclusions['game_sha256']):
        raise ValueError('Invalid excluded content hash')
    groups_seen.update(exclusions['groups'])
    identities['game_sha256'].update(exclusions['game_sha256'])

    groups_by_family = defaultdict(set)
    needed = quotas['bootstrap'] + len(rounds) * (quotas['screen'] + quotas['confirm'])
    for tasks, label in zip(development_batches(plan), _batch_labels(len(rounds))):
        check_batch(tasks, label, dict.fromkeys(MIXED_FAMILIES, quotas[label.split('/')[-1]]), plan['seed'], {'train'})
        for task in tasks:
            groups_by_family[task['family']].add(task['group_id'])
    margin_review = plan.get('independent_review', {}).get('rule') == v6_independent.MARGIN_RULE
    for i, tasks in enumerate(blocks):
        # The block order is registered verbatim. Each individual review game must have its own group.
        if len({t['group_id'] for t in tasks}) != len(tasks):
            raise ValueError('Repeated ALFWorld group within an independent review block')
        reserved_groups = groups_seen
        if margin_review:
            batch = rounds[i]
            same_round = [*batch['screen'], *batch['confirm'], *(plan['bootstrap'] if i == 0 else [])]
            reserved_groups = set(exclusions['groups']) | {t['group_id'] for t in plan['final'] + same_round}
        check_batch(tasks, f'independent/{i}', None, plan['seed'], {'train'}, reserved_groups)
        if 'fixed_test134' in plan:
            review_seed = _seed(plan['seed'], 'review-block', i)
            if any(t.get('actor_seed') != _seed(review_seed, 'independent', t['id']) for t in tasks):
                raise ValueError('Independent review Actor seeds differ from their registered block')
        for task in tasks:
            groups_by_family[task['family']].add(task['group_id'])
    for family, capacity in plan['capacities'].items():
        games = capacity['eligible_train_games']
        groups = capacity['eligible_train_groups']
        reserve_needed = sum(sum(t['family'] == family for t in block) for block in blocks)
        if (type(games) is not int or type(groups) is not int or games < needed + reserve_needed
                or not len(groups_by_family[family]) <= groups <= games):
            raise ValueError(f'Invalid development capacity for {family}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-v6-panel', type=Path, help='Reuse its exact validated development schedule')
    parser.add_argument('--frozen-test134', type=Path, help='Registered ALFWorld baseline table')
    parser.add_argument('--games', type=Path)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--holdout-registration', type=Path)
    parser.add_argument('--exclude-development-manifest', type=Path,
                        help='Exclude all development groups and content in this v6 registration')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rounds', type=int, default=FORMAL_ROUNDS)
    parser.add_argument('--v62-independent-review', action='store_true', help='Reserve four independent blocks while packing the full development panel')
    for phase, value in FORMAL_QUOTAS.items():
        parser.add_argument(f'--{phase}-per-family', type=int, default=value)
    args = parser.parse_args(argv)
    if args.original_v6_panel or args.frozen_test134:
        if (not args.original_v6_panel or not args.frozen_test134 or args.games or args.metadata
                or args.holdout_registration or args.exclude_development_manifest or args.v62_independent_review):
            parser.error('Use --original-v6-panel and --frozen-test134 together without asset generation options')
        plan = register_test134(read(args.original_v6_panel), read(args.frozen_test134))
        save_registration(args.out, plan)
        print(f'{args.out}  {digest(plan)}')
        return
    if not (args.games and args.metadata and args.holdout_registration):
        parser.error('Generating a development schedule requires --games, --metadata and --holdout-registration')
    excluded = []
    if args.exclude_development_manifest:
        other = read(args.exclude_development_manifest)
        validate_manifest(other)
        excluded = [task for batch in [*development_batches(other), *_review_blocks(other)] for task in batch]
    plan = build_manifest(args.games, args.metadata, read(args.holdout_registration), seed=args.seed, rounds=args.rounds,
                          bootstrap_per_family=args.bootstrap_per_family, screen_per_family=args.screen_per_family,
                          confirm_per_family=args.confirm_per_family, excluded_groups=[t['group_id'] for t in excluded],
                          excluded_content=[t['game_sha256'] for t in excluded], independent_review=args.v62_independent_review)
    save_registration(args.out, plan)
    print(f'{args.out}  {digest(plan)}')


if __name__ == '__main__':
    main()
