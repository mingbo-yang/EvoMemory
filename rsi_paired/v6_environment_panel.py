"""Bind a v6 development schedule to the original non-ALFWorld test134 registration.

This entry point registers task identities. Environment assets and native Actor/grader
parity are checked separately before a campaign can consume the table.
"""
import argparse
from pathlib import Path
import re
import unicodedata

from evomem.common import digest, file_hash, read
from .panel import V6_PROTOCOL, save_registration


def _text_key(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Expected nonempty public task text')
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _task(environment, row, seed, final, goal_count):
    """Only public identity and observation fields go into the common task envelope."""
    task_id = row['id']
    if not isinstance(task_id, str) or not task_id or type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('Invalid task ID or Actor seed')
    split = 'train'
    if environment == 'apps':
        split = 'test' if final else 'train'
        native_id = row['native_id']
        if (type(native_id) is not int or not 0 <= native_id < 5000
                or task_id != f'apps/{split}/{native_id:04d}' or row['split'] != split
                or row['family'] not in ('call_based', 'stdio')):
            raise ValueError('APPS native problem, interface or split changed')
        family = row['family']
        public = dict(native_id=native_id, prompt=row['prompt'])
        content_key = _text_key(public['prompt'])
    elif environment == 'hotpotqa':
        split = 'dev' if final else 'train'
        if not re.fullmatch(r'[a-fA-F0-9]{24}', task_id):
            raise ValueError('Unexpected HotpotQA native question ID')
        family = environment
        public = dict(question=row['question'])
        content_key = _text_key(public['question'])
    elif environment == 'webshop':
        split = 'test' if final else 'train'
        index = row['index']
        if (type(index) is not int or task_id != f'webshop/{index}'
                or not (0 <= index < 500 if final else 1500 <= index < goal_count)
                or not re.fullmatch(r'[0-9a-f]{64}', row['instruction_sha256'])):
            raise ValueError('WebShop native goal, instruction or official split changed')
        family = environment
        public = dict(index=index, instruction_sha256=row['instruction_sha256'])
        content_key = public['instruction_sha256']
    else:
        raise ValueError('Expected apps, hotpotqa or webshop')
    if not final and row.get('split') != 'train':
        raise ValueError('Development requires an explicitly registered training item')
    return dict(id=task_id, environment=environment, family=family, split=split,
                seed=seed, actor_seed=seed, **public), content_key


def register(development_path, frozen_path):
    development, frozen = read(development_path), read(frozen_path)
    environment = frozen['environment']
    frozen_hash = file_hash(frozen_path)
    if (frozen.get('kind') != 'formal' or frozen.get('evaluation_protocol') != 'baseline-test134-v1'
            or development.get('environment') != environment
            or frozen.get('seed') != 42 or development.get('seed') != 42
            or development.get('validation_test_sha256') != frozen_hash):
        raise ValueError('Development and frozen source registrations do not match')
    raw_final, seeds = frozen['evaluation'], frozen['actor_seeds']
    if len(raw_final) != 134 or len(seeds) != 134 or set(seeds) != {t['id'] for t in raw_final}:
        raise ValueError('Expected 134 ordered evaluation tasks with unique IDs and an Actor seed each')
    goal_count = frozen.get('goal_count')
    final, seen_ids, seen_content = [], set(), set()
    for row in raw_final:
        task, key = _task(environment, row, seeds[row['id']], True, goal_count)
        final.append(task)
        seen_ids.add(task['id'])
        seen_content.add(key)
    rounds = development['rounds']
    if (len(development['bootstrap']) != 60 or len(rounds) != 10
            or any(set(rd) != {'screen', 'confirm'} or len(rd['screen']) != 60
                   or len(rd['confirm']) != 90 for rd in rounds)):
        raise ValueError('Expected a 60-task bootstrap and ten 60/90 development rounds')

    def register_batch(rows):
        tasks = []
        for row in rows:
            task, key = _task(environment, row, row.get('actor_seed'), False, goal_count)
            if task['id'] in seen_ids or key in seen_content:
                raise ValueError('Development reuses a task ID or public content: ' + task['id'])
            seen_ids.add(task['id'])
            seen_content.add(key)
            tasks.append(task)
        return tasks

    bootstrap = register_batch(development['bootstrap'])
    schedule = [{p: register_batch(rd[p]) for p in ('screen', 'confirm')} for rd in rounds]
    panel = dict(protocol=V6_PROTOCOL, data_schema='interactive-baseline-test134-v1',
                 environment=environment, scope='formal', seed=42,
                 families=['call_based', 'stdio'] if environment == 'apps' else [environment],
                 development_sha256=file_hash(development_path), frozen_sha256=frozen_hash,
                 goal_count=goal_count, bootstrap=bootstrap, rounds=schedule, final=final)
    panel['frozen_order_hash'] = digest(final)
    validate_manifest(panel)
    return panel


def validate_manifest(panel):
    env = panel['environment']
    if (env not in ('apps','hotpotqa','webshop') or panel['protocol'] != V6_PROTOCOL
            or panel['data_schema'] != 'interactive-baseline-test134-v1' or panel['seed'] != 42
            or panel['families'] != (['call_based','stdio'] if env == 'apps' else [env])
            or any(not re.fullmatch(r'[a-f0-9]{64}',panel[k])
                   for k in ('development_sha256', 'frozen_sha256'))
            or panel['frozen_order_hash'] != digest(panel['final'])):
        raise ValueError('Invalid interactive registration identity or frozen order')
    if env == 'webshop' and (type(panel['goal_count']) is not int or panel['goal_count'] < 3060):
        raise ValueError('Invalid WebShop goal count')
    formal = panel['scope'] == 'formal'
    if not formal and panel['scope'] != 'engineering':
        raise ValueError('Unknown interactive registration scope')
    rd_count = 10 if formal else 2
    expected = (60,60,90,134) if formal else (len(panel['families']),)*4
    if (len(panel['bootstrap']) != expected[0] or len(panel['rounds']) != rd_count
            or any(set(rd) != {'screen','confirm'} or len(rd['screen']) != expected[1]
                   or len(rd['confirm']) != expected[2] for rd in panel['rounds'])
            or len(panel['final']) != expected[3]):
        raise ValueError('Invalid development or frozen quotas')
    batches = [panel['bootstrap'], *[rd[phase] for rd in panel['rounds'] for phase in ('screen','confirm')],
               panel['final']]
    ids, content = set(), set()
    for index, batch in enumerate(batches):
        is_frozen = index == len(batches)-1 and formal
        for row in batch:
            public, key = _task(env, row, row['actor_seed'], is_frozen, panel['goal_count'])
            if row != public or row['id'] in ids or (key in content and not is_frozen):
                raise ValueError('Repeated or altered registered task')
            if is_frozen and key in development_keys:
                raise ValueError('Public task content shared between development and final')
            ids.add(row['id'])
            content.add(key)
        if index == len(batches)-2:
            development_keys = set(content)


def make_smoke(formal):
    """Exercise two rounds and a held-out engineering comparison using only train tasks."""
    validate_manifest(formal)
    if formal['scope'] != 'formal':
        raise ValueError('Expected a formal input schedule')
    def choose(rows):
        return [next(row for row in rows if row['family'] == family) for family in formal['families']]
    panel = dict(formal, scope='engineering', bootstrap=choose(formal['bootstrap']),
                 rounds=[{p: choose(rd[p]) for p in ('screen','confirm')} for rd in formal['rounds'][:2]],
                 final=choose(formal['rounds'][2]['confirm']))
    panel['frozen_order_hash'] = digest(panel['final'])
    validate_manifest(panel)
    return panel


def hotpot_review_blocks(panel, train, exclusions, count=96):
    """Draw unused training questions by public identity only, independent of model or scores."""
    from .v6_panel import development_batches
    from .workflow import _seed

    seen = [row for batch in development_batches(panel) for row in batch] + panel['final'] + list(exclusions)
    ids = {row['id'] for row in seen}
    questions = {_text_key(row['question']) for row in seen}
    ordered = sorted(train, key=lambda row: digest([panel['seed'], 'v6.2-hotpot-review', row['_id']]))
    tasks = []
    for row in ordered:
        task_id, question = row['_id'], row['question']
        key = _text_key(question)
        if task_id in ids or key in questions:
            continue
        ids.add(task_id)
        questions.add(key)
        actor_seed = _seed(panel['seed'], 'independent-actor', task_id)
        task, _ = _task('hotpotqa', dict(id=task_id, question=question, split='train'), actor_seed, False, None)
        tasks.append(task)
        if len(tasks) == count:
            return tasks
    raise ValueError('Insufficient unused HotpotQA questions for independent review')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--frozen', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--smoke-out', type=Path, help='Also register a two-round train-only engineering panel')
    parser.add_argument('--hotpot-review-train', type=Path,
                        help='Register v6.2 with four independent 24-question blocks from the pinned training pool')
    parser.add_argument('--review-exclude', type=Path, action='append', default=[],
                        help='Prior development pilot registration with a tasks list to exclude from review')
    args = parser.parse_args(argv)
    panel = register(args.development, args.frozen)
    smoke = make_smoke(panel) if args.smoke_out else None
    if args.hotpot_review_train:
        from .v6_panel import with_independent_review
        baseline = read(args.frozen)
        if panel['environment'] != 'hotpotqa' or file_hash(args.hotpot_review_train) != baseline['train_sha256']:
            parser.error('HotpotQA independent review requires its baseline-registered training pool')
        excluded = [row for batch in baseline['development'] for rows in batch.values() for row in rows]
        for path in args.review_exclude:
            excluded.extend(read(path)['tasks'])
        reserve = hotpot_review_blocks(panel, read(args.hotpot_review_train), excluded, 96 + int(smoke is not None))
        panel = with_independent_review(panel, [reserve[i:i+24] for i in range(0, 96, 24)])
        if smoke:
            smoke = with_independent_review(smoke, [[reserve[-1]]])
    elif args.review_exclude:
        parser.error('--review-exclude requires --hotpot-review-train')
    save_registration(args.out, panel)
    if smoke:
        save_registration(args.smoke_out, smoke)
    print(f'{args.out}  {digest(panel)}')


if __name__ == '__main__':
    main()
