"""Bind v5 to the original formal games or register a disjoint engineering round."""
import re
from zipfile import ZipFile

from evomem.common import digest, file_hash
from .coevolution_panel import validate_registered_task
from .mixed_panel import VAL_SPLITS, _catalogue, validate_mixed_manifest
from .panel import (COEVOLUTION_MIXED_10X60_PROTOCOL, MIXED_FAMILIES, V5_FORMAL, V5_SMOKE,
                    V51_FORMAL, V51_SMOKE, V52_FORMAL, V52_SMOKE, V52_PROTOCOLS, STORAGE_EVOLUTION_PROTOCOLS,
                    V5_FORMAL_PROTOCOLS, V5_SMOKE_PROTOCOLS, V51_REPAIR_LIMIT, _task, validate_mixed_round)


def storage_evolution_policy():
    from phase1_codegen.protocol import CAPACITY_TOKENS
    from phase1_codegen.storage_budget import MIN_CAPACITY_TOKENS, MAX_CAPACITY_TOKENS
    return dict(default_tokens=CAPACITY_TOKENS, min_tokens=MIN_CAPACITY_TOKENS,
                max_tokens=MAX_CAPACITY_TOKENS, scope="per_family",
                shared_format_syntax_storage_repairs_per_candidate=V51_REPAIR_LIMIT)


def register_v5(original, *, games=None, metadata=None, storage_evolution=False, skip_empty_primary=False):
    validate_mixed_manifest(original)
    parent_hash = digest(original)
    extra = {"storage_evolution": storage_evolution_policy()} if storage_evolution or skip_empty_primary else {}
    formal_protocol, smoke_protocol = V5_FORMAL, V5_SMOKE
    if skip_empty_primary:
        formal_protocol, smoke_protocol = V52_FORMAL, V52_SMOKE
        extra["primary_policy"] = "skip_without_new_mechanism"
    elif storage_evolution:
        formal_protocol, smoke_protocol = V51_FORMAL, V51_SMOKE
    if games is None and metadata is None:
        return dict(original, protocol=formal_protocol,
                    original_registration_hash=parent_hash, **extra)
    if games is None or metadata is None or (file_hash(games), file_hash(metadata)) != (
            original['games_sha256'], original['metadata_sha256']):
        raise ValueError('Engineering registration requires both original ALFWorld archives')
    previous = [*original['selection'], *original['final']]
    previous.extend(t for batch in original['batches'] for rows in batch.values() for t in rows)
    groups = {t['group_id'] for t in [*original['selection'], *original['final']]}
    used = {t['game_sha256'] for t in previous}
    seed = original['seed']
    batch = {phase: [] for phase in ('learning', 'primary', 'meta')}
    with ZipFile(games) as games_zip, ZipFile(metadata) as meta_zip:
        pool = _catalogue(games_zip, meta_zip, seed)
        for family in MIXED_FAMILIES:
            options = sorted(pool[family]['train'], key=lambda r: digest([seed, 'v5-engineering', r[1]]))
            for phase in batch:
                choice = next((r for r in options if r[0] not in groups and r[2] not in used), None)
                if choice is None:
                    raise ValueError(f'Insufficient disjoint engineering games for {family}')
                group, member, sha = choice
                groups.add(group)
                used.add(sha)
                batch[phase].append(_task(member, sha, family, meta_zip, seed))
    plan = dict(protocol=smoke_protocol, **extra, scope='engineering', family='mixed', families=list(MIXED_FAMILIES),
                seed=seed, games_sha256=original['games_sha256'], metadata_sha256=original['metadata_sha256'],
                original_registration_hash=parent_hash, rounds=1, batch_size=6, batches=[batch],
                budget={'per_round': {'episodes': 78, 'infrastructure_attempts': 2}})
    validate_registration(plan)
    return plan


def validate_registration(plan):
    if plan['protocol'] in STORAGE_EVOLUTION_PROTOCOLS:
        if plan.get('storage_evolution') != storage_evolution_policy():
            raise ValueError('Changed v5.1 storage or repair limits')
        plan = {k: v for k, v in plan.items() if k != 'storage_evolution'}
    if plan['protocol'] in V52_PROTOCOLS:
        if plan.get('primary_policy') != 'skip_without_new_mechanism':
            raise ValueError('Missing v5.2 primary policy')
        plan = {k: v for k, v in plan.items() if k != 'primary_policy'}
    if plan['protocol'] in V5_FORMAL_PROTOCOLS:
        source = dict(plan, protocol=COEVOLUTION_MIXED_10X60_PROTOCOL)
        source_hash = source.pop('original_registration_hash')
        validate_mixed_manifest(source)
        if digest(source) != source_hash:
            raise ValueError('The v5 task table differs from the original registration')
        return
    if (plan['protocol'] not in V5_SMOKE_PROTOCOLS or plan['scope'] != 'engineering' or plan['rounds'] != 1
            or plan['batch_size'] != 6 or len(plan['batches']) != 1
            or plan['families'] != list(MIXED_FAMILIES) or plan['family'] != 'mixed'
            or type(plan['seed']) is not int or not re.fullmatch(r'[0-9a-f]{64}', plan['original_registration_hash'])
            or plan['budget'] != {'per_round': {'episodes': 78, 'infrastructure_attempts': 2}}):
        raise ValueError('Invalid v5 smoke registration')
    batch = plan['batches'][0]
    validate_mixed_round(batch, 1)
    development = [t for rows in batch.values() for t in rows]
    final = plan.get('final', [])
    if not isinstance(final, list):
        raise ValueError('Engineering final panel must contain registered holdout tasks')
    for task in final:
        if task['family'] not in MIXED_FAMILIES:
            raise ValueError('Unknown engineering final task family')
        validate_registered_task(task, plan['seed'], task['family'], VAL_SPLITS)
    tasks = development + final
    for key in ('id', 'group_id', 'archive_member', 'game_sha256'):
        if len({t[key] for t in tasks}) != len(tasks):
            raise ValueError('Repeated engineering game')
    for task in development:
        validate_registered_task(task, plan['seed'], task['family'], {'train'})
