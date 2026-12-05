import json

import pytest

from evomem.common import file_hash
from rsi_paired.v6_environment_panel import register


def write(path, value):
    path.write_text(json.dumps(value))


def panel(tmp_path, environment):
    def row(index, final):
        if environment == 'apps':
            split = 'test' if final else 'train'
            item = dict(id=f'apps/{split}/{index:04d}', native_id=index, prompt=f'{split} problem {index}',
                        family='stdio', split=split, tests_total=4)
        elif environment == 'hotpotqa':
            item = dict(id=f'{index:024x}', question=f'Question {index}?')
            if not final:
                item.update(type='comparison', level='easy')
        else:
            item = dict(id=f'webshop/{index}', index=index, instruction_sha256=f'{index:064x}')
        if not final:
            item.update(actor_seed=index + 5, split='train')
        return item

    frozen_rows = [row(index, True) for index in reversed(range(134))]
    frozen = dict(environment=environment, kind='formal', evaluation_protocol='baseline-test134-v1',
                  seed=42, evaluation=frozen_rows, actor_seeds={r['id']: i + 9 for i, r in enumerate(frozen_rows)})
    if environment == 'webshop':
        frozen['goal_count'] = 12087
    frozen_file = tmp_path / 'frozen.json'
    write(frozen_file, frozen)
    tasks = [row(index, False) for index in range(1500, 3060)]
    rd = [dict(screen=tasks[i:i + 60], confirm=tasks[i + 60:i + 150]) for i in range(60, 1560, 150)]
    training = dict(environment=environment, seed=42, validation_test_sha256=file_hash(frozen_file),
                    bootstrap=tasks[:60], rounds=rd)
    train_file = tmp_path / 'train.json'
    write(train_file, training)
    return train_file, frozen_file, training, frozen


@pytest.mark.parametrize('environment', ['apps', 'hotpotqa', 'webshop'])
def test_binds_native_identity_order_seed_and_only_public_inputs(tmp_path, environment):
    train_file, frozen_file, _, source = panel(tmp_path, environment)
    bound = register(train_file, frozen_file)
    assert [row['id'] for row in bound['final']] == [row['id'] for row in source['evaluation']]
    assert [row['actor_seed'] for row in bound['final']] == list(source['actor_seeds'].values())
    assert not {'level', 'type', 'tests_total'}.intersection(bound['bootstrap'][0])


def test_late_content_reuse_and_missing_seed_are_rejected(tmp_path):
    train, frozen, original, test_source = panel(tmp_path, 'hotpotqa')
    row = original['rounds'][-1]['confirm'][-1]
    saved = row['question']
    row['question'] = ' ' + test_source['evaluation'][0]['question'].swapcase() + ' '
    write(train, original)
    with pytest.raises(ValueError, match='reuses'):
        register(train, frozen)
    row['question'] = saved
    del row['actor_seed']
    write(train, original)
    with pytest.raises(ValueError, match='Actor seed'):
        register(train, frozen)


def test_rejects_training_goal_in_official_webshop_validation_range(tmp_path):
    train, frozen, original, _ = panel(tmp_path, 'webshop')
    original['bootstrap'][0].update(id='webshop/1499', index=1499)
    write(train, original)
    with pytest.raises(ValueError, match='official split'):
        register(train, frozen)


def test_hotpot_review_uses_only_unique_unused_public_questions():
    from rsi_paired.v6_environment_panel import hotpot_review_blocks

    def public(number, question):
        return {'id': f'{number:024x}', 'question': question}

    old = public(1, 'Already registered?')
    excluded = public(2, 'Previous pilot?')
    rows = [old, excluded, public(3, ' previous PILOT? '), public(4, 'New A?'), public(5, 'New B?')]
    train = [{'_id': r['id'], 'question': r['question'], 'answer': 'host private'} for r in rows]
    panel = {'bootstrap': [old], 'rounds': [], 'final': [], 'seed': 42}
    tasks = hotpot_review_blocks(panel, train, [excluded], count=2)
    assert {t['id'] for t in tasks} == {rows[-1]['id'], rows[-2]['id']}
    assert all('answer' not in t and t['actor_seed'] == t['seed'] for t in tasks)
    assert tasks == hotpot_review_blocks(panel, reversed(train), [excluded], count=2)
