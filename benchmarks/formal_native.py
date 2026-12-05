"""Run the registered baseline interactive environment and grader with a v6 Hook transaction."""
import copy
import importlib
import json
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

from evomem.common import append, digest, file_hash, read, write
from evomem.services import LocalLLM
from phase1_codegen.hooks import HookSession
from phase1_codegen.policy import Rejected
from phase1_codegen.program import WorkerStartupError

BUDGET = {'apps': (4, 4096), 'hotpotqa': (7, 512), 'webshop': (15, 512)}


def _json_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        yield from (json.loads(line) for line in stream)


def _external_modules(root, environment):
    """Load unchanged environment files under a private package, injecting our host interfaces.

    The transferred files use relative imports into the baseline host. The v6 host
    supplies persistence, Actor transport and its staged ProgramSession. All game
    transitions, action parsing, the multi-step loop and native scoring remain upstream.
    """
    root = Path(root).resolve()
    files = ['interactive', environment]
    if environment == 'hotpotqa':
        files.append('hotpot_fullwiki')
    if environment == 'webshop':
        files.append('webshop_prepare')
    hashes = {name: file_hash(root / 'environments' / (name + '.py')) for name in files}
    package = '_evomemory_baseline_' + digest([str(root), hashes])
    if package not in sys.modules:
        def module(name, *, path=None, **attrs):
            full = package + ('.' + name if name else '')
            loaded = ModuleType(full)
            if path is not None:
                loaded.__path__ = [str(path)]
            loaded.__dict__.update(attrs)
            sys.modules[full] = loaded
            return loaded
        module('', path=root)
        module('environments', path=root / 'environments')
        module('artifacts', file_hash=file_hash, fingerprint=digest, read=read, save=write, rows=_json_rows)
        module('client', Client=_Actor)
        module('service', actor_example=_actor_example)
        module('methods', path=root / 'methods')
        module('methods.program', ProgramSession=_HookProvider)
        # webshop_prepare exposes its CLI in addition to constants used by native_environment.
        if environment == 'webshop':
            module('runtime', ROOT=root.parent, configure=None)
    return (importlib.import_module(f'{package}.environments.{environment}'),
            importlib.import_module(f'{package}.environments.interactive'), hashes)


def _actor_example(profile, environment):
    return profile.get('actor', {}).get('examples', {}).get(environment, '')


class _Actor:
    """Baseline Client.ask interface with immutable v6 request evidence."""
    def __init__(self, evaluator):
        self.evaluator = evaluator

    def ask(self, messages, calls, role, seed, output_limit, **options):
        engine = self.evaluator
        if role != 'actor' or seed != self.task['actor_seed'] + len(calls):
            raise ValueError('Actor call outside the registered per-task seed sequence')
        generation = dict(model=engine.model_name, temperature=0, top_p=1, seed=seed,
                          max_tokens=output_limit, chat_template_kwargs={'enable_thinking': False})
        model = engine.profile
        generation.update(model.get('chat_options', {}))
        generation.update(model.get('actor', {}).get('chat_options', {}))
        generation.update(options)
        if (generation['model'] != engine.model_name or generation['temperature'] != 0
                or generation['top_p'] != 1 or generation['seed'] != seed
                or generation['max_tokens'] != BUDGET[engine.environment][1]):
            raise ValueError('Invalid Actor generation parameters')
        request = dict(generation, messages=messages)
        prompt = engine.tokenizer.chat_count(messages)
        if prompt + output_limit > engine.context:
            raise ValueError(f'Actor needs {prompt}+{output_limit} tokens within {engine.context}')
        start = time.monotonic()
        row = dict(kind='model', role='actor', task_id=self.task['id'], phase=self.phase, seed=seed,
                   model_name=engine.model_name, model_fingerprint=engine.model_fingerprint,
                   request_hash=digest(request), messages=copy.deepcopy(messages), original_message_hash=digest(messages),
                   request_parameters=generation, local_prompt_tokens=prompt, ok=False)
        try:
            response = engine.service.client.post(engine.service.base + '/chat/completions', json=request)
            response.raise_for_status()
            result = response.json()
            choice = result['choices'][0]
            usage = result['usage']
            text = choice['message'].get('content')
            if (result['model'] != engine.model_name or not isinstance(text, str)
                    or choice['finish_reason'] not in ('stop', 'length')
                    or any(type(usage.get(k)) is not int for k in ('prompt_tokens', 'completion_tokens'))):
                raise RuntimeError('Unverified native Actor response')
            row.update(ok=True, answer=text, finish_reason=choice['finish_reason'], response_id=result.get('id'),
                       prompt_tokens=usage['prompt_tokens'], completion_tokens=usage['completion_tokens'])
            self.provider.delivery(row)
            return text
        except Exception as exc:
            row['error'] = type(exc).__name__
            raise
        finally:
            row['elapsed'] = time.monotonic() - start
            append(engine.ledger, row)
            calls.append(row)


class _HookProvider:
    """Forward public baseline transitions to the real transactional HookSession."""
    def __init__(self, hook, episode):
        self.hook = hook
        self.episode = episode
        self.injections = []
        self.steps = []
        self.feedback = None

    def _text(self):
        slot = self.hook.current_memory
        return json.dumps(slot, ensure_ascii=False, indent=2) if slot else ''

    def start(self, goal, observation, calls, seed):
        self.episode['goal'] = goal
        self.opening = {'goal': goal, 'obs': observation}
        self.hook.emit('task_start', dict(step=0, visible=self.opening))
        return self._text()

    def before(self, observation):
        index = len(self.steps)
        visible = dict(goal=self.episode['goal'], obs=observation)
        self.hook.emit('before_action', dict(step=index, attempt=index, visible=visible))
        return self._text()

    def delivery(self, row):
        messages = row['messages']
        system = messages[0]['content']
        text = self._text()
        if text and not system.endswith('\n\nExperience from previous tasks:\n' + text):
            raise ValueError('Rendered memory differs from Actor message')
        step = len(self.steps)
        self.injections.append(dict(task_id=self.episode['task_id'], step=step, attempt=step,
            event_sequence=self.hook.trace[-1]['sequence'], memory=copy.deepcopy(self.hook.current_memory),
            actor_request_hash=row['request_hash'], system_hash=digest(system),
            original_user_prompt_hash=digest(messages[-1]['content']), actor_delivery_verified=True))

    def observe(self, transition):
        index = len(self.steps)
        self.steps.append(copy.deepcopy(transition))
        self.hook.emit('after_observation', dict(step=index+1, attempt=index, action=transition['action'],
            visible=dict(goal=self.episode['goal'], obs=transition['next_observation'])))

    def finish(self, public, calls, seed):
        if public['history'] != self.steps:
            raise ValueError('Native step stream differs from public history')
        self.feedback = public['score']
        self.episode.update(history=self.steps, done=public['done'], score=self.feedback)
        self.hook.finish(self.episode)
        return None


class FormalNativeEvaluator:
    def __init__(self, root, tasks, tokenizer, model_fingerprint, *, base_url, model_name, environment,
                 registration, settings, actor_profile=None, context_tokens=32768):
        if environment not in BUDGET or registration['environment'] != environment or context_tokens != 32768:
            raise ValueError('Unsupported formal environment or Actor window')
        self.environment = environment
        self.root = Path(root)
        self.model_name, self.model_fingerprint = model_name, model_fingerprint
        self.tokenizer, self.context = tokenizer, context_tokens
        self.profile = actor_profile or {}
        if self.profile.get('id', model_name) != model_name:
            raise ValueError('Formal Actor profile is for another model')
        module, interactive, source = _external_modules(settings['baseline_root'], environment)
        self.step_limit, self.output_limit = BUDGET[environment]
        self.tasks = {t['id']: digest(t) for t in tasks}
        self.ledger = self.root / 'actor.jsonl'
        self.runner = self
        self.fingerprint = digest(dict(adapter=file_hash(__file__), reference=source, environment=environment,
            registration=digest(registration), actor_profile=self.profile, model_fingerprint=model_fingerprint,
            budget=BUDGET[environment], context=context_tokens))
        self.service = LocalLLM(tokenizer, self.ledger, model_fingerprint, base_url=base_url, model_name=model_name)
        self.actor = _Actor(self)
        self._play = interactive.Interactive.play
        self.example = _actor_example(self.profile, environment)
        self.action_protocol = None
        if environment == 'apps':
            from benchmarks.math_apps import apps_tasks
            from benchmarks.math_apps.apps_prepare import FILES
            store = Path(settings['apps']).resolve()
            if apps_tasks.ARCHIVE.resolve() != store / 'apps_archive':
                raise ValueError('EVOMEMORY_BENCHMARK_DATA must identify the registered APPS assets')
            expected = {store / 'apps_public.jsonl': registration['source'],
                        apps_tasks.ARCHIVE / 'source_identities.json': registration['identity_sha256']}
            expected.update({apps_tasks.ARCHIVE / (split+'.jsonl'): value[1] for split,value in FILES.items()})
            for path, wanted in expected.items():
                if file_hash(path) != wanted:
                    raise ValueError('APPS source differs from registration: '+str(path))
            self.make_game = module.Game
            self.action_protocol = module.ACTION_PROTOCOL
        elif environment == 'hotpotqa':
            from importlib import import_module
            fullwiki = import_module(module.__package__ + '.hotpot_fullwiki')
            search, gold = fullwiki.load(registration, settings)
            self.make_game = lambda task: module.Game(task, search, gold[task['id']])
        else:
            expected = registration['assets']
            root = Path(settings['webshop_formal'])
            if digest(expected) != registration['source'] or any(file_hash(root/k) != v for k,v in expected.items()):
                raise ValueError('WebShop source or index differs from registration')
            env = module.native_environment(settings, formal=True)
            if len(env.server.goals) != registration['goal_count']:
                raise ValueError('WebShop native goal count changed')
            self.make_game = lambda task: module.Game(env, task)
        self.check_tasks(tasks)

    def check_tasks(self, tasks):
        for task in tasks:
            if task['environment'] != self.environment or digest(task) != self.tasks.get(task['id']):
                raise ValueError('Unregistered native task or changed task metadata')

    def close(self):
        self.service.client.close()

    def episode(self, task, bank, phase, seed, *, allow_write=True):
        self.check_tasks([task])
        bank_before = bank.fingerprint
        ep = dict(task_id=task['id'], family=task['family'], environment=self.environment, phase=phase,
                  seed=seed, environment_seed=task['seed'], executor='baseline.environments.'+self.environment+'.Game',
                  synthetic=False, program_hash=bank.program.hash, program_identity_hash=bank.program.identity_hash,
                  history=[], score=None, done=False, error=None, native_reward_verified=False)
        hook = HookSession(bank.for_task(task,self.environment), task, allow_write=allow_write)
        provider = _HookProvider(hook, ep)
        self.actor.task, self.actor.phase, self.actor.provider = task, phase, provider
        game = self.make_game(task)
        driver = SimpleNamespace(factory=lambda _: game, budget=self.step_limit, client=self.actor,
            output_limit=self.output_limit, environment=self.environment, example=self.example,
            action_protocol=self.action_protocol)
        start = self.ledger.stat().st_size if self.ledger.is_file() else 0
        try:
            public, _, _ = self._play(driver, task, task['actor_seed'], self.ledger.parent / 'baseline',
                                      'v6', None, provider=provider, phase=phase)
            score = public['score']
            if type(score) not in (int, float) or score not in (0, 1):
                raise ValueError('Unverified formal success indicator')
            metrics = dict(public.get('metrics', {}), success=int(score))
            if self.environment == 'hotpotqa':
                metrics['em'] = int(score)
            if self.environment == 'apps':
                grade = game.result
                metrics['private_judge_status'] = grade['status'] if grade else 'no_submission'
                metrics['private_all_passed'] = bool(grade and grade['score'] == 1)
            ep.update(public_feedback=provider.feedback, score=int(score), metrics=metrics, native_reward_verified=True)
            if not verify_saved_score(ep):
                raise ValueError('Native primary/secondary outcome disagrees with official grader')
            if allow_write:
                hook.publish()
            else:
                hook.close()
        except WorkerStartupError:
            raise
        except Rejected as exc:
            ep.update(error=f'{type(exc).__name__}: {exc}', score=None, native_reward_verified=False)
            hook.abort(ep['error'])
        ep['native_recorder'] = dict(initial=getattr(provider,'opening',{}),
            steps=[dict(action_took=row['action'], obs=row['next_observation']) for row in provider.steps],
            reward=ep['score'])
        ep.update(memory_hook=dict(hook.summary(), injections=provider.injections), memory_hash_before=bank_before,
                  memory_hash_after=bank.fingerprint, actor_ledger_start=start,
                  actor_ledger_end=self.ledger.stat().st_size if self.ledger.is_file() else start,
                  generated_memory_write_calls=int(hook.committed))
        append(self.ledger.with_name('canonical_episodes.jsonl'), ep)
        return ep


def verify_saved_score(ep):
    env = ep['environment']
    if (env not in BUDGET or ep['executor'] != 'baseline.environments.'+env+'.Game'
            or ep['synthetic'] is not False or ep['native_reward_verified'] is not True):
        return False
    m = ep['metrics']
    success = m['success']
    if type(success) is not int or success not in (0,1) or success != ep['score']:
        return False
    if env == 'webshop':
        reward = m['reward']
        return (type(reward) in (int,float) and 0 <= reward <= 1
                and success == int(reward == 1.) and reward == (ep['public_feedback'] or 0.))
    if ep['public_feedback'] is not None:
        return False
    if env == 'hotpotqa':
        return m['em'] == success and type(m['f1']) in (int,float) and 0 <= m['f1'] <= 1
    return type(m['private_all_passed']) is bool and m['private_all_passed'] == success and (
        m['private_judge_status'] == 'passed') == bool(success)


def verify_completed(ep, task, label, seed, actors, before, bank):
    if not (verify_saved_score(ep) and ep['task_id'] == task['id'] and ep['family'] == task['family']
            and ep['environment'] == task['environment'] and ep['phase'] == label and ep['seed'] == seed
            and ep['environment_seed'] == task['seed'] and ep['memory_hook']['committed']
            and ep['memory_hash_before'] == before['memory_hash'] and ep['memory_hash_after'] == bank.fingerprint
            and ep['generated_memory_write_calls'] == 1 and ep['program_hash'] == bank.program.hash):
        raise RuntimeError('Formal native episode identity, score or memory binding changed')
    history = ep['history']
    steps = ep['native_recorder']['steps']
    delivery = ep['memory_hook']['injections']
    if not 0 < len(history) == len(steps) == len(actors) == len(delivery) <= BUDGET[ep['environment']][0]:
        raise RuntimeError('Missing formal native transitions or Actor evidence')
    for i,(row,step,actor,slot) in enumerate(zip(history,steps,actors,delivery)):
        params = actor['request_parameters']
        if (not actor['ok'] or actor['seed'] != task['actor_seed']+i or params['seed'] != actor['seed']
                or params['temperature'] != 0 or params['top_p'] != 1 or params['max_tokens'] != BUDGET[ep['environment']][1]
                or digest(dict(params, messages=actor['messages'])) != actor['request_hash']
                or not slot['actor_delivery_verified'] or slot['actor_request_hash'] != actor['request_hash']
                or row['action'] != step['action_took'] or row['next_observation'] != step['obs']):
            raise RuntimeError('Formal native request, memory delivery or transition changed')
