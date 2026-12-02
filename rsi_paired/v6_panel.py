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

FORMAL_QUOTAS = dict(bootstrap=10, screen=10, confirm=15)
FORMAL_ROUNDS = 10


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


def build_manifest(games_path, metadata_path, holdout_registration, *, seed=42, rounds=FORMAL_ROUNDS,
                   bootstrap_per_family=10, screen_per_family=10, confirm_per_family=15,
                   excluded_groups=(), excluded_content=()):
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
    panels = {label: {} for label in labels}
    capacities = {}
    with ZipFile(games_path) as games, ZipFile(metadata_path) as metadata:
        catalog = _catalogue(games, metadata, seed)
        for family in MIXED_FAMILIES:
            rows = [row for row in catalog[family]['train']
                    if row[0] not in reserved_groups and row[2] not in reserved_content]
            capacities[family] = dict(eligible_train_games=len(rows), eligible_train_groups=len({r[0] for r in rows}))
            selected = _allocate(rows, sizes, seed, family)
            for label, batch in zip(labels, selected):
                panels[label][family] = [_task(member, sha, family, metadata, seed) for _, member, sha in batch]

    tasks = {label: _interleave(panels[label], seed, label) for label in labels}
    plan = dict(protocol=V6_PROTOCOL, scope=scope, family='mixed', families=list(MIXED_FAMILIES), seed=seed,
                games_sha256=GAME_SHA, metadata_sha256=holdout_registration['metadata_sha256'],
                holdout_registration_hash=digest(holdout_registration), holdout_seed=holdout_registration['seed'],
                holdout_hash=digest([selection, final]), quotas_per_family=quotas, capacities=capacities,
                development_exclusions=exclusions,
                bootstrap=tasks['bootstrap'],
                rounds=[{phase: tasks[f'{i}/{phase}'] for phase in ('screen', 'confirm')}
                        for i in range(1, rounds + 1)], selection=selection, final=final)
    validate_manifest(plan)
    return plan


def development_batches(plan):
    yield plan['bootstrap']
    for batch in plan['rounds']:
        if not isinstance(batch, dict) or set(batch) != {'screen', 'confirm'}:
            raise ValueError('Every v6 round needs screen and confirm panels')
        yield batch['screen']
        yield batch['confirm']


def validate_manifest(plan):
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

    def check_batch(tasks, label, quota, seed, splits):
        if not isinstance(tasks, list) or Counter(t['family'] for t in tasks) != quota:
            raise ValueError(f'Invalid per-family quotas for {label}')
        _check_order(tasks, seed, label)
        groups = {t['group_id'] for t in tasks}
        if groups_seen & groups:
            raise ValueError(f'ALFWorld group reused across batches at {label}')
        groups_seen.update(groups)
        for task in tasks:
            validate_registered_task(task, seed, task['family'], splits)
            for field, used in identities.items():
                if task[field] in used:
                    raise ValueError(f'Repeated {field} at {label}')
                used.add(task[field])

    holdout_seed = plan['holdout_seed']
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
    for family, capacity in plan['capacities'].items():
        games = capacity['eligible_train_games']
        groups = capacity['eligible_train_groups']
        if (type(games) is not int or type(groups) is not int or games < needed
                or not len(groups_by_family[family]) <= groups <= games):
            raise ValueError(f'Invalid development capacity for {family}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--holdout-registration', type=Path, required=True)
    parser.add_argument('--exclude-development-manifest', type=Path,
                        help='Exclude all development groups and content in this v6 registration')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rounds', type=int, default=FORMAL_ROUNDS)
    for phase, value in FORMAL_QUOTAS.items():
        parser.add_argument(f'--{phase}-per-family', type=int, default=value)
    args = parser.parse_args(argv)
    excluded = []
    if args.exclude_development_manifest:
        other = read(args.exclude_development_manifest)
        validate_manifest(other)
        excluded = [task for batch in development_batches(other) for task in batch]
    plan = build_manifest(args.games, args.metadata, read(args.holdout_registration), seed=args.seed, rounds=args.rounds,
                          bootstrap_per_family=args.bootstrap_per_family, screen_per_family=args.screen_per_family,
                          confirm_per_family=args.confirm_per_family, excluded_groups=[t['group_id'] for t in excluded],
                          excluded_content=[t['game_sha256'] for t in excluded])
    save_registration(args.out, plan)
    print(f'{args.out}  {digest(plan)}')


if __name__ == '__main__':
    main()
