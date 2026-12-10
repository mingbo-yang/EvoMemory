"""Register fresh second-confirmation ALFWorld games for the margin-three rule."""
import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from evomem.common import digest, file_hash, read
from rsi_paired.mixed_panel import _catalogue, _interleave
from rsi_paired.panel import _task, save_registration
from rsi_paired.v6_independent import MARGIN_RULE, RULE
from rsi_paired.v6_panel import (MARGIN_REVIEW_QUOTAS, development_batches, validate_manifest,
                                 with_independent_review)
from rsi_paired.workflow import _seed


def assign_games(rows, exclusions, quota, family):
    """Allocate unique games across rounds and at most one trial per group within each round."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow

    round_count = len(exclusions)
    source, sink = 0, 1
    round_nodes = list(range(2, 2 + round_count))
    game_start = 2 + round_count
    next_node = game_start + len(rows)
    arcs = [(source, node, quota) for node in round_nodes]
    by_group = defaultdict(list)
    for offset, (group, _, _) in enumerate(rows):
        game_node = game_start + offset
        by_group[group].append(game_node)
        arcs.append((game_node, sink, 1))

    group_nodes = []
    for round_node, blocked in zip(round_nodes, exclusions, strict=True):
        nodes = []
        for group, games in by_group.items():
            if group in blocked:
                continue
            group_node = next_node
            next_node += 1
            nodes.append((group_node, games))
            arcs.append((round_node, group_node, 1))
            arcs.extend((group_node, game_node, 1) for game_node in games)
        group_nodes.append(nodes)

    starts, ends, capacities = zip(*arcs, strict=True)
    graph = csr_matrix((capacities, (starts, ends)), shape=(next_node, next_node))
    result = maximum_flow(graph, source, sink)
    if result.flow_value != quota * round_count:
        raise ValueError(f'{family} can only supply {result.flow_value} of {quota * round_count} fresh games')
    flow = result.flow.tocsr()
    return [[rows[game_node - game_start] for group_node, games in nodes for game_node in games
             if flow[group_node, game_node] == 1] for nodes in group_nodes]


def register(original, games_path, metadata_path):
    validate_manifest(original)
    if (original['independent_review']['rule'] != RULE or 'fixed_test134' not in original
            or file_hash(games_path) != original['games_sha256']
            or file_hash(metadata_path) != original['metadata_sha256']):
        raise ValueError('Expected a frozen v6.2 ALFWorld task table and its original archives')

    seed = original['seed']
    excluded = original['development_exclusions']
    blocks = [*development_batches(original), original['final'], *original['independent_review']['blocks']]
    used_games = set(excluded['game_sha256']) | {t['game_sha256'] for batch in blocks for t in batch}
    protected = set(excluded['groups']) | {t['group_id'] for t in original['final']}
    blocked_by_round = []
    for index, batch in enumerate(original['rounds']):
        scheduled = [*batch['screen'], *batch['confirm'], *(original['bootstrap'] if index == 0 else [])]
        blocked_by_round.append(protected | {t['group_id'] for t in scheduled})

    rounds = [{} for _ in blocked_by_round]
    with ZipFile(games_path) as games, ZipFile(metadata_path) as metadata:
        catalog = _catalogue(games, metadata, seed)
        for family, quota in MARGIN_REVIEW_QUOTAS.items():
            eligible = [r for r in catalog[family]['train'] if r[0] not in protected and r[2] not in used_games]
            eligible.sort(key=lambda r: digest([seed, MARGIN_RULE, r[1]]))
            allocated = assign_games(eligible, blocked_by_round, quota, family)
            for groups, entries in zip(rounds, allocated, strict=True):
                groups[family] = [_task(member, sha, family, metadata, seed) for _, member, sha in entries]

    review = []
    for index, families in enumerate(rounds):
        block = _interleave(families, seed, ['confirm90', index])
        review_seed = _seed(seed, 'review-block', index)
        for task in block:
            task['actor_seed'] = _seed(review_seed, 'independent', task['id'])
        review.append(block)
    return with_independent_review(original, review, rule=MARGIN_RULE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'games', 'metadata', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    panel = register(read(args.original), args.games, args.metadata)
    save_registration(args.output, panel)
    print(f'{args.output}  {digest(panel)}')


if __name__ == '__main__':
    main()
