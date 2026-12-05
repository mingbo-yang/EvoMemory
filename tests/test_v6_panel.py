"""Synthetic ALFWorld development registration with sibling trials and fixed legacy holdouts."""
from collections import Counter
from copy import deepcopy

import pytest

from evomem.common import digest, read, write
from rsi_paired import mixed_panel, v6_panel
from rsi_paired.panel import MIXED_FAMILIES
from tests.test_mixed_panel import synthetic_mixed_manifest


@pytest.fixture
def assets(tmp_path, monkeypatch):
    original = synthetic_mixed_manifest(tmp_path, monkeypatch)
    pools = mixed_panel._catalogue()
    for family, splits in pools.items():
        rows = []
        held = next(t for t in original['selection'] if t['family'] == family)
        # One eligible-looking training sibling of the selection panel and one content alias.
        member = f"json_2.1.1/train/{held['group_id']}/sibling/game.tw-pddl"
        rows.append((held['group_id'], member, digest(member)))
        for i, (group, member, _) in enumerate(splits['train'][:110]):
            for trial in range(3):
                member = f'json_2.1.1/train/{group}/synthetic-trial-{trial}/game.tw-pddl'
                sha = held['game_sha256'] if (i, trial) == (0, 0) else digest(member)
                rows.append((group, member, sha))
        splits['train'] = rows
    monkeypatch.setattr(v6_panel, '_catalogue', lambda *args: pools)
    monkeypatch.setattr(v6_panel, '_task', mixed_panel._task)
    monkeypatch.setattr(v6_panel, 'file_hash', mixed_panel.file_hash)
    return tmp_path / 'mixed-synthetic.zip', original


SMALL = dict(seed=74, rounds=2, bootstrap_per_family=1, screen_per_family=1, confirm_per_family=1)


def test_disjoint_formal_and_engineering_registrations(tmp_path, assets):
    zip_path, original = assets
    source_path = tmp_path / 'source.json'
    smoke_path = tmp_path / 'small.json'
    formal_path = tmp_path / 'formal.json'
    write(source_path, original)
    common = ['--games', str(zip_path), '--metadata', str(zip_path), '--holdout-registration', str(source_path)]
    v6_panel.main(common + ['--seed', '74', '--rounds', '2', '--bootstrap-per-family', '1',
                            '--screen-per-family', '1', '--confirm-per-family', '1', '--out', str(smoke_path)])
    formal_args = common + ['--exclude-development-manifest', str(smoke_path), '--out', str(formal_path)]
    v6_panel.main(formal_args)
    v6_panel.main(formal_args)
    small, formal = read(smoke_path), read(formal_path)
    assert (small['scope'], formal['scope']) == ('engineering', 'formal')
    assert small['seed'] != small['holdout_seed'] == original['seed']
    small_tasks = [t for batch in v6_panel.development_batches(small) for t in batch]
    excluded = formal['development_exclusions']
    assert {t['group_id'] for t in small_tasks} == set(excluded['groups'])
    assert {t['game_sha256'] for t in small_tasks} == set(excluded['game_sha256'])
    assert len(small_tasks) == len(excluded['groups']) == 30

    for plan in [small, formal]:
        for field in ['selection', 'final']:
            assert plan[field] == original[field]
        v6_panel.validate_manifest(plan)

    batches = list(v6_panel.development_batches(formal))
    assert [len(rows) for rows in batches] == [60] + [60, 90] * 10
    tasks = [t for rows in batches for t in rows]
    assert Counter(t['family'] for t in tasks) == dict.fromkeys(MIXED_FAMILIES, 260)
    for key in ('id', 'archive_member', 'game_sha256'):
        unique = {t[key] for t in tasks}
        assert len(unique) == len(tasks)
        assert unique.isdisjoint(t[key] for t in small_tasks + original['selection'] + original['final'])
    groups = [{t['group_id'] for t in rows} for rows in batches]
    all_groups = set.union(*groups)
    assert sum(map(len, groups)) == len(all_groups) < len(tasks)
    assert all_groups.isdisjoint(t['group_id'] for t in small_tasks + original['selection'] + original['final'])


def test_corruption_and_content_aliases(assets):
    zip_path, original = assets
    plan = v6_panel.build_manifest(zip_path, zip_path, original, **SMALL)
    for defect in ['cross_batch_group', 'content', 'quota', 'holdout', 'excluded']:
        altered = deepcopy(plan)
        target = altered['rounds'][1]['confirm'][0]
        first = next(t for t in altered['bootstrap'] if t['family'] == target['family'])
        if defect == 'cross_batch_group':
            member = first['archive_member'].replace('synthetic-trial-', 'synthetic-sibling-')
            target.update(group_id=first['group_id'], room=first['room'], archive_member=member,
                          id='rsi-alfworld/' + digest(member)[:18],
                          seed=int(digest([plan['seed'], 'environment', member])[:8], 16) % 2147483647)
        elif defect == 'content':
            target['game_sha256'] = first['game_sha256']
        elif defect == 'quota':
            altered['rounds'][0]['screen'].pop()
        elif defect == 'holdout':
            altered['final'].pop()
        else:
            altered['development_exclusions']['groups'].append(target['group_id'])
        with pytest.raises(ValueError):
            v6_panel.validate_manifest(altered)

    with pytest.raises(ValueError, match='at least two'):
        v6_panel.build_manifest(zip_path, zip_path, original, **dict(SMALL, rounds=1))
    with pytest.raises(ValueError, match='eligible games'):
        v6_panel.build_manifest(zip_path, zip_path, original, **dict(SMALL, screen_per_family=300))


def test_tight_group_capacity_can_require_exact_packing():
    groups = [3, 2, 2, 2, 2, 1, 1]
    rows = [(str(group), trial, digest([group, trial])) for group, n in enumerate(groups) for trial in range(n)]
    sizes = [1, 1, 4, 1, 4]
    batches = v6_panel._allocate(rows, sizes, 42, 'synthetic')
    assert [len(b) for b in batches] == sizes
    owners = [{row[0] for row in batch} for batch in batches]
    assert sum(map(len, owners)) == len(set.union(*owners))


def test_test134_preserves_development_and_separates_actor_and_environment_seed(assets):
    from rsi_paired.workflow import _seed
    zip_path, original_v5 = assets
    source = v6_panel.build_manifest(zip_path, zip_path, original_v5, **SMALL)
    # Construct independent held-out fixture games with identities valid for the pinned holdout seed.
    baseline = []
    for i in range(134):
        row = deepcopy(source['final'][i % len(source['final'])])
        parts = row['archive_member'].split('/')
        parts[1], parts[3] = 'valid_unseen', f'new-synthetic-{i}'
        member = '/'.join(parts)
        row.update(archive_member=member, game_sha256=digest(member), split='valid_unseen',
                   seed=_seed(source['holdout_seed'], 'environment', member),
                   id='rsi-alfworld/' + digest(member)[:18])
        baseline.append(row)
    seeds = {t['id']: i + 10 for i,t in enumerate(baseline)}
    frozen = dict(evaluation=baseline, actor_seeds=seeds, kind='formal', environment='alfworld',
                  evaluation_protocol='baseline-test134-v1', seed=source['holdout_seed'],
                  games_sha256=source['games_sha256'], metadata_sha256=source['metadata_sha256'])
    plan = v6_panel.register_test134(source, frozen)
    assert [task['id'] for task in plan['final']] == [t['id'] for t in baseline]
    assert [task['actor_seed'] for task in plan['final']] == list(seeds.values())
    assert plan['selection'] == []
    for old, new in zip(v6_panel.development_batches(source), v6_panel.development_batches(plan)):
        assert old == [{k: v for k,v in t.items() if k != 'actor_seed'} for t in new]
    for defect in ('seed', 'order', 'dev_seed'):
        changed = deepcopy(plan)
        if defect == 'seed':
            changed['final'][0]['actor_seed'] += 1
        elif defect == 'order':
            changed['final'].reverse()
        else:
            changed['rounds'][0]['confirm'][0].pop('actor_seed')
        changed['holdout_hash'] = digest([changed['selection'], changed['final']])
        with pytest.raises(ValueError, match='seed|Actor seed'):
            v6_panel.validate_manifest(changed)
