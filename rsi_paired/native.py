"""Private, sequential ALFWorld panels using the original ALMA actor and native reward."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path

from evomem.actor_transport import ACTOR_CONTEXT_TOKENS
from evomem.inkling_alfworld import logical_actor_rows, verified_budget_failure
from evomem.common import append, digest, file_hash, read, write
from phase1_codegen.alfworld_goal import AlfworldGoalError, GOAL_CONTRACT, bind_opening_goal
from phase1_codegen.hooks import replay_episode
from phase1_codegen.memory import CodeMemory
from phase1_codegen.native import NativeEvaluator
from phase1_codegen.outcomes import candidate_hook_failure
from phase1_codegen.policy import Rejected
from phase1_codegen.program import BASELINE_SOURCE, Program, WorkerStartupError
from . import witness
from .panel import V6_PROTOCOL, MIXED_PROTOCOLS, NATIVE_PAIRED_PROTOCOLS, STORAGE_EVOLUTION_PROTOCOLS, MEMORY_PROTOCOLS
from .workflow import LearningMechanismError, PROTOCOL, _read, _sync_directory, _write


def _wire(episode):
    # Replay preserves the order of visible mappings: candidates can iterate over them.
    return json.dumps(episode, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def _archive_episode(attempt, episode, learning_dir=None):
    """Publish the exact bytes seen by replay before a completion can reference them."""
    raw = _wire(episode)
    episode_hash = hashlib.sha256(raw).hexdigest()
    path = attempt / 'episode.json'
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    # The canonical JSONL is key-sorted. Keep both the original ordering and
    # the independent runner/Actor receipts durable before publishing complete.json.
    for name in ('canonical_episodes.jsonl', 'actor.jsonl'):
        with (attempt / name).open('rb') as stream:
            os.fsync(stream.fileno())
    _sync_directory(attempt)
    if learning_dir is not None:
        learning_dir.mkdir(exist_ok=True)
        archive = learning_dir / (episode_hash + '.json')
        try:
            os.link(path, archive)
        except FileExistsError:
            if file_hash(archive) != episode_hash:
                raise ValueError('Conflicting learning episode archive')
        _sync_directory(learning_dir)
        _sync_directory(learning_dir.parent)
    return episode_hash


def _prefix(previous, episode_hash):
    return digest([previous, episode_hash])


def learning_failure_evidence(directory, result):
    row = result['row']
    return dict(task_id=row['task_id'], native_score=None, episode_hash=row['episode_hash'],
                candidate_error=row['candidate_error'], result_hash=digest(result),
                receipt=f'native/episodes/{directory.name}/learning_failure.json')


def _candidate_error(ep):
    if ep.get('error') == 'OutputTruncated' and ep.get('actor_output_failures'):
        return dict(event='actor', error_type=ep['error'], receipts=ep['actor_output_failures'])
    rejected, = (e for e in ep['memory_hook']['events'] if e.get('status') == 'rejected')
    message = rejected['error']
    return dict(event=rejected['event']['type'], step=rejected['event']['step'], error_type=rejected['error_type'],
                message=message[:1024], omitted_chars=max(0, len(message)-1024), error_hash=digest(message))


def _evidence(ep, before, after, actors, *, episode_hash=None):
    hook = ep.get('memory_hook') or {}
    previous, changes, samples = {}, 0, []
    for item in hook.get('injections', []):
        if not item.get('actor_delivery_verified'):
            continue
        memory = item['memory']
        if memory != previous:
            changes += 1
            if len(samples) < 2:
                rows = memory.get('entries', [])
                samples.append(dict(step=item['step'], ids=[r['id'] for r in rows],
                                    sample=rows[0]['experience'][:240] if rows else ''))
        previous = memory
    history = ep.get('history') or []
    cost = dict(actor_requests=len(actors),
                actor_calls=sum(r.get('kind') == 'model' for r in actors),
                prompt_tokens=sum(r.get('prompt_tokens') or 0 for r in actors),
                completion_tokens=sum(r.get('completion_tokens') or 0 for r in actors),
                missing_usage=sum(r.get('prompt_tokens') is None or r.get('completion_tokens') is None
                                  for r in actors if r.get('kind') == 'model'),
                hook_model_calls=hook.get('usage', {}).get('model_calls', 0))
    evidence = dict(goal=ep.get('goal', '')[:300], steps=len(history),
                    first_action=history[0]['action'] if history else None,
                    last_action=history[-1]['action'] if history else None,
                    last_observation=history[-1].get('next_observation', '')[:300] if history else None,
                    stored_tokens_before=before['stored_tokens'], stored_tokens_after=after['stored_tokens'],
                    storage_sample_before=before['state_wire'][:240], storage_sample_after=after['state_wire'][:240],
                    exposed_memory_changes=changes, injected_readouts=samples,
                    events=len(hook.get('events', [])), model_calls=cost['hook_model_calls'],
                    review_witness=witness.review_witness(ep, logical_actor_rows(actors), episode_hash=episode_hash, bank=before))
    return evidence, cost


def _verify_completed(ep, task, label, seed, actors, before, bank):
    if bank.context.get('alfworld_goal_contract') == GOAL_CONTRACT:
        opening = {'visible': ep['native_recorder']['initial']}
        receipt = bind_opening_goal(opening)
        first = ep['memory_hook']['events'][0]
        if (receipt['status'] != 'bound' or first.get('goal_binding') != receipt
                or first['event'].get('type') != 'task_start' or first['event'].get('goal') != opening['goal']
                or first['event']['visible'] != opening['visible'] or opening['goal'] != ep['goal']):
            raise RuntimeError('ALFWorld task_start.goal does not match the recorded public opening')
    steps = ep['native_recorder']['steps']
    reward = ep['native_recorder']['reward']
    history = ep['history']
    injections = ep['memory_hook']['injections']
    if 'actor_seed' in task:
        for step, actor in enumerate(actors):
            params = actor.get('request_parameters', {})
            expected_seed = task['actor_seed'] + step
            if (params.get('seed') != expected_seed or actor['seed'] != expected_seed
                    or params.get('temperature') != 0 or params.get('top_p') != 1
                    or digest(dict(params, messages=actor['messages'])) != actor['request_hash']):
                raise RuntimeError('Actor request differs from its registered task seed or generation parameters')
    if not (ep['task_id'] == task['id'] and ep['family'] == task['family']
            and ep['environment'] == 'alfworld' and ep['phase'] == label
            and ep['executor'] == 'ALMA.Agent_Workflow.run_single_task' and ep['synthetic'] is False
            and ep['native_reward_verified'] is True and ep['seed'] == seed
            and ep['environment_seed'] == task['seed'] and ep['score'] == reward and reward in (0, 1)
            and reward == (steps[-1]['scores'] if steps else 0)
            and [r['action'] for r in history] == [s['action_took'] for s in steps]
            and 0 < len(actors) <= NativeEvaluator.step_limit and len(steps) <= len(actors)
            and len(actors) == len(injections)
            and all(r.get('ok') and i['actor_delivery_verified'] and r['request_hash'] == i['actor_request_hash']
                    for r, i in zip(actors, injections))
            and ep['memory_hash_before'] == before['memory_hash'] and ep['memory_hash_after'] == bank.fingerprint
            and ep['memory_hook']['complete'] and ep['memory_hook']['committed']
            and ep['generated_memory_write_calls'] == 1 and ep['program_hash'] == bank.program.hash):
        raise RuntimeError('ALFWorld actor, native reward or terminal memory receipt failed validation')


def native_executor(environment):
    if environment == 'alfworld':
        return 'ALMA.Agent_Workflow.run_single_task'
    if environment in ('hotpotqa', 'webshop', 'apps'):
        return f'baseline.environments.{environment}.Game'
    raise ValueError('Unknown native environment')


def verify_formal_metrics(episode, row):
    from benchmarks.formal_native import verify_saved_score
    return (episode['environment'] == row['environment']
            and verify_saved_score(episode)
            and row.get('metrics') == episode['metrics']
            and episode['score'] == row['native_score'] == row['score'])


class Native:
    """Each public bank is a mapping from family to a validated, exact-program snapshot."""

    environment = 'alfworld'

    def __init__(self, root, tasks, tokenizer, model_fingerprint, *, base_url, model_name, capabilities=None,
                 learning_archive=None, protocol=PROTOCOL, runtime_root=None, actor_parameters=None,
                 context_tokens=ACTOR_CONTEXT_TOKENS, baseline_alfworld=False, inkling_alfworld_example=None,
                 formal_environment=None):
        if protocol not in (PROTOCOL, *NATIVE_PAIRED_PROTOCOLS):
            raise ValueError("Unknown ALFWorld evaluation protocol")
        self.root = Path(root).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.tokenizer = tokenizer
        self.capabilities = capabilities
        self.protocol = protocol
        self.learning_archive = Path(learning_archive) if learning_archive is not None else self.root / "learning"
        runtime_root = self.root if runtime_root is None else runtime_root
        if formal_environment is None:
            environment_context = {'environment': 'alfworld', 'memory_scope': 'family'}
            if protocol in MEMORY_PROTOCOLS:
                environment_context['alfworld_goal_contract'] = GOAL_CONTRACT
            self.engine = NativeEvaluator(runtime_root, tasks, tokenizer, model_fingerprint, environment_context,
                                          capabilities=capabilities, base_url=base_url, model_name=model_name,
                                          actor_parameters=actor_parameters, context_tokens=context_tokens,
                                          baseline_alfworld=baseline_alfworld, inkling_alfworld_example=inkling_alfworld_example)
        else:
            from benchmarks.formal_native import FormalNativeEvaluator
            if (protocol != V6_PROTOCOL or formal_environment.get('environment') not in ('webshop', 'hotpotqa', 'apps')
                    or set(formal_environment) != {'environment', 'registration', 'settings', 'actor_profile'}):
                raise ValueError('Expected a registered v6 formal native environment')
            self.environment = formal_environment['environment']
            self.engine = FormalNativeEvaluator(runtime_root, tasks, tokenizer, model_fingerprint, base_url=base_url,
                                                model_name=model_name, context_tokens=context_tokens, **formal_environment)
        self.model_name = model_name
        self.model_fingerprint = model_fingerprint
        identity = dict(adapter=file_hash(__file__), witness=file_hash(witness.__file__), engine=self.engine.fingerprint)
        if protocol != PROTOCOL:
            identity['protocol'] = protocol
        if self.environment != 'alfworld':
            identity['environment'] = self.environment
        elif protocol in MEMORY_PROTOCOLS:
            identity['alfworld_goal_contract'] = GOAL_CONTRACT
        self.fingerprint = digest(identity)
        self.job = None

    def close(self):
        self.engine.close()

    def set_job(self, path):
        self.job = str(Path(path).resolve())

    def _bank(self, program, memories, family):
        context = dict(environment=self.environment, memory_scope='family', family=family)
        if self.environment == 'alfworld' and getattr(self, 'protocol', PROTOCOL) in MEMORY_PROTOCOLS:
            context['alfworld_goal_contract'] = GOAL_CONTRACT
        variable_storage = getattr(self, 'protocol', PROTOCOL) in STORAGE_EVOLUTION_PROTOCOLS
        if family not in memories:
            return CodeMemory(program, [], self.tokenizer, context, capabilities=self.capabilities,
                              variable_storage=variable_storage)
        bank = CodeMemory.from_snapshot(program, memories[family], self.tokenizer, context,
                                        capabilities=self.capabilities, variable_storage=variable_storage)
        if bank.family != family:
            raise ValueError('Task Memory snapshot belongs to another family')
        return bank

    def _learning_episode(self, row):
        if getattr(self, 'v6', None) is not None and 'publication' in row:
            return self.v6.published_episode(row)
        episode_hash = row['episode_hash']
        if not isinstance(episode_hash, str) or not re.fullmatch('[0-9a-f]{64}', episode_hash):
            raise ValueError('Invalid learning episode reference')
        path = self.root / 'learning' / (episode_hash + '.json')
        if not path.is_file():
            path = self.learning_archive / (episode_hash + '.json')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != episode_hash:
            raise ValueError('Learning episode digest changed')
        ep = json.loads(raw)
        if (ep['phase'] != 'learning' or row['phase'] != 'learning' or ep['error']
                or ep['task_id'] != row['task_id'] or ep['family'] != row['family']
                or ep['native_reward_verified'] is not True or ep['score'] != row['score']
                or ep['environment'] != self.environment or ep['memory_hook']['committed'] is not True):
            raise ValueError('Ledger must reference verified learning episodes of this dataset')
        return ep

    def verified_learning_evidence(self, ledger):
        """Bind each learning row to the code that actually executed it."""
        if getattr(self, 'v6', None) is not None:
            return self.v6.verified_learning_evidence(ledger)
        return [dict(row, program_hash=self._learning_episode(row)['program_hash']) for row in ledger]

    def prepare(self, mechanism, starting_mechanism, initial_memory, ledger, *,
                metrics_dir=None, resume_after=(), replay_workers=1):
        """Clone exact source or replay the same family-specific formal learning prefix."""
        old_program, program = Program(starting_mechanism), Program(mechanism)
        chains, seen = {}, set()
        for row in ledger:
            if row['task_id'] in seen or row['phase'] != 'learning':
                raise ValueError('Repeated or non-learning task in the formal prefix')
            seen.add(row['task_id'])
            family = row['family']
            chains[family] = _prefix(chains.get(family, digest([])), row['episode_hash'])
        if set(chains) != set(initial_memory):
            raise ValueError('Formal learning prefix has different task families than the mother')
        for family, chain in chains.items():
            if self._bank(old_program, initial_memory, family).source_log_hash != chain:
                raise ValueError('Mother memory does not bind the registered learning prefix')
        if program.hash == old_program.hash:
            return dict(initial_memory)
        banks = {}
        started = time.monotonic()
        read_seconds = replay_seconds = 0.
        completed = resumed_from = 0
        # v6 supplies completed publication boundaries. Each candidate job owns
        # its checkpoint; its state cannot be reused by another source or prefix.
        checkpoint = Path(metrics_dir) / 'replay-checkpoint.json' if resume_after else None
        if checkpoint is not None:
            binding = dict(version=1, runtime=self.fingerprint, source=program.hash,
                           mother=old_program.hash, memory=digest(initial_memory), ledger=digest(ledger))
        if checkpoint is not None and checkpoint.exists():
            receipt = _read(checkpoint)
            progress = receipt['progress']
            completed = progress['completed']
            if (receipt['binding'] != binding or receipt['progress_hash'] != digest(progress)
                    or type(completed) is not int or completed not in resume_after):
                raise ValueError('Replay checkpoint differs from the registered candidate or learning prefix')
            # Keep archive integrity checks on restart even for already replayed rows.
            prior_chains = {}
            for row in ledger[:completed]:
                reading = time.monotonic()
                episode = self._learning_episode(row)
                read_seconds += time.monotonic() - reading
                family = episode['family']
                prior_chains[family] = _prefix(prior_chains.get(family, digest([])), row['episode_hash'])
            snapshots = progress['banks']
            if set(snapshots) != set(prior_chains) or set(progress['costs']) != set(prior_chains):
                raise ValueError('Replay checkpoint family banks differ from the completed prefix')
            for family, chain in prior_chains.items():
                bank = self._bank(program, snapshots, family)
                stats = progress['costs'][family]
                if (bank.source_log_hash != chain or set(stats) != set(bank.stats)
                        or stats['stored_tokens'] != bank.stats['stored_tokens']):
                    raise ValueError('Replay checkpoint state or costs do not match the completed prefix')
                bank.stats.update(stats)
                banks[family] = bank
            read_seconds += progress['read_verify_seconds']
            replay_seconds = progress['replay_seconds']
            resumed_from = completed
        from .family_replay import replay_rows
        try:
            with replay_rows(native=self, program=program, ledger=ledger, start=completed, banks=banks,
                             boundaries=resume_after, metrics_dir=metrics_dir, workers=replay_workers,
                             replay=replay_episode) as results:
                for result in results:
                    row, family, bank = result.row, result.family, result.bank
                    read_seconds += result.read_seconds
                    replay_seconds += result.replay_seconds
                    if bank is not None:
                        banks[family] = bank
                    if result.error is not None:
                        exc = result.error
                        if (not result.replay_attempted or not isinstance(exc, Rejected)
                                or isinstance(exc, (WorkerStartupError, AlfworldGoalError))):
                            raise exc
                        from .workflow import ContractError
                        error = ContractError(str(exc))
                        if hasattr(exc, 'budget_violation'):
                            if metrics_dir is not None:
                                _write(Path(metrics_dir) / 'replay-rejection.json',
                                       dict(exc.budget_violation, source=program.hash, family=family,
                                            episode_hash=row['episode_hash'], task_id=row['task_id']))
                            if getattr(self, "protocol", None) in STORAGE_EVOLUTION_PROTOCOLS:
                                error.budget_violation = dict(exc.budget_violation, family=family)
                        if (getattr(self, 'implementation_version', None) == 'evomemory-v6.2'
                                and hasattr(exc, 'public_event_violation')):
                            error.public_event_violation = dict(exc.public_event_violation, family=family)
                            if metrics_dir is not None:
                                _write(Path(metrics_dir) / 'replay-rejection.json',
                                       dict(error.public_event_violation, source=program.hash, family=family,
                                            episode_hash=row['episode_hash'], task_id=row['task_id']))
                        raise error from exc
                    bank.source_log_hash = _prefix(bank.source_log_hash, row['episode_hash'])
                    completed += 1
                    if checkpoint is not None and completed in resume_after:
                        progress = dict(completed=completed, read_verify_seconds=read_seconds,
                                        replay_seconds=replay_seconds, costs={f: b.stats for f, b in banks.items()},
                                        banks={f: b.export_snapshot() for f, b in banks.items()})
                        _write(checkpoint, dict(binding=binding, progress=progress, progress_hash=digest(progress)))
            prepared = {k: b.export_snapshot() for k, b in banks.items()}
        finally:
            if metrics_dir is not None:
                _write(Path(metrics_dir) / 'replay-timing.json', dict(source=program.hash, records=len(ledger),
                       completed=completed, read_verify_seconds=read_seconds, replay_seconds=replay_seconds,
                       elapsed=time.monotonic() - started, costs={f: b.stats for f, b in banks.items()},
                       **({'resumed_from': resumed_from} if checkpoint is not None else {})))
        if metrics_dir is None:
            append(self.root / 'preparations.jsonl', dict(source=program.hash, records=len(ledger),
                   parents={f: s['snapshot_hash'] for f, s in initial_memory.items()},
                   prepared={f: s['snapshot_hash'] for f, s in prepared.items()},
                   elapsed=time.monotonic()-started, costs={f: b.stats for f, b in banks.items()}))
        return prepared

    def learn(self, mechanism, memory, task, seed):
        split = Path(task['archive_member']).parts[1] if self.environment == 'alfworld' else task['split']
        if task.get('environment', 'alfworld') != self.environment or split != 'train':
            raise ValueError('Formal learning can only consume the active dataset training split')
        updated, row = self._episode(Program(mechanism), memory, task, seed, 'learning', None, 0)
        return updated, row

    def evaluate(self, mechanism, pre_memory, tasks, seeds):
        if len(tasks) != len(seeds) or not tasks:
            raise ValueError('Panel requires one seed per task')
        self.engine.check_tasks(tasks)
        program = Program(mechanism)
        panel = digest(dict(tasks=tasks, seeds=seeds, pre=pre_memory, program=program.hash,
                            evaluator=self.fingerprint))
        private = dict(pre_memory)
        rows = []
        for index, (task, seed) in enumerate(zip(tasks, seeds)):
            private, row = self._episode(program, private, task, seed, 'panel', panel, index)
            rows.append(row)
        return rows

    def _episode(self, program, memory, task, seed, label, panel, index, *, with_receipt=False):
        self.engine.check_tasks([task])
        family = task['family']
        bank = self._bank(program, memory, family)
        before = bank.export_snapshot()
        binding = dict(version=2, evaluator=self.fingerprint, source=program.hash,
                       initial=before['snapshot_hash'], task=digest(task), seed=seed,
                       scope=label, panel=panel, index=index, job=self.job)
        if self.environment != 'alfworld':
            binding['environment'] = self.environment
        directory = self.root / 'episodes' / digest(binding)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (directory/'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            blocked = directory/'learning_failure.json'
            complete = directory/'complete.json'
            if blocked.is_file():
                if complete.exists():
                    raise ValueError('Learning task has both a failure and a completion')
                complete = blocked
            if complete.is_file():
                result = read(complete)
                if result['binding'] != binding or result['result_hash'] != digest(result['result']):
                    raise ValueError('Native completion binding or result changed')
                result = result['result']
                raw = directory / result['attempt']
                if (result['episode_wire'] != 'episode.json'
                        or file_hash(raw/'episode.json') != result['row']['episode_hash']
                        or file_hash(raw/'canonical_episodes.jsonl') != result['canonical_hash']
                        or file_hash(raw/'actor.jsonl') != result['actor_hash']):
                    raise ValueError('Native receipt contents changed')
                if label == 'learning' and result['row']['status'] == 'completed':
                    self._learning_episode(result['row'])
            else:
                result = self._execute(directory, program, bank, before, task, seed, label)
                if result['row']['status'] == 'deployed_learning_hook_failure':
                    complete = blocked
                _write(complete, dict(binding=binding, result=result, result_hash=digest(result)))
            if complete == blocked:
                if result['row']['status'] != 'deployed_learning_hook_failure' or label != 'learning':
                    raise ValueError('Invalid deployed learning failure receipt')
                if not with_receipt:
                    raise LearningMechanismError(learning_failure_evidence(directory, result))
            if complete == blocked or result['row']['status'] == 'method_eval_failure':
                unchanged = (dict(memory), result['row'])
                return (*unchanged, directory.name) if with_receipt else unchanged
            snapshot = result['snapshot']
            if getattr(self, "protocol", PROTOCOL) in MIXED_PROTOCOLS and (
                    result['row']['family'] != family or snapshot['family'] != family
                    or snapshot['families'] != [family] or snapshot['memory_scope'] != 'family'
                    or json.loads(snapshot['context_wire']).get('family') != family):
                raise ValueError('Native episode returned a different task-family bank')
            updated = dict(memory)
            updated[family] = snapshot
            return (updated, result['row'], directory.name) if with_receipt else (updated, result['row'])

    def _execute(self, directory, program, bank, before, task, seed, label):
        # A model response can be unknown after a crash. Retain the attempt and
        # never silently resample it. Explicitly classified infrastructure
        # failures allow one retry on a later invocation under the same binding.
        attempts = sorted(directory.glob('attempt-*'))
        if attempts and not (attempts[-1]/'infrastructure.json').is_file():
            raise RuntimeError(f'Ambiguous native attempt requires reconciliation: {attempts[-1]}')
        if len(attempts) >= 2:
            raise RuntimeError(f'Native infrastructure retry exhausted: {directory}')
        dest = directory / f'attempt-{len(attempts)}'
        dest.mkdir()
        ledger = dest/'actor.jsonl'
        ledger.touch()
        self.engine.runner.ledger = ledger
        try:
            ep = self.engine.runner.episode(task, bank, label, seed, allow_write=True)
            with (dest/'canonical_episodes.jsonl').open() as source:
                if json.loads(source.readline()) != ep or source.readline():
                    raise RuntimeError('Unexpected canonical ALFWorld episode')
            with ledger.open() as source:
                actors = [row for line in source if (row := json.loads(line)).get('role') == 'actor']
            if (ep['actor_ledger_start'] != 0 or ep['actor_ledger_end'] != ledger.stat().st_size
                    or any(r.get('task_id') != task['id'] or r.get('phase') != label
                           or r.get('model_name') != self.model_name
                           or r.get('model_fingerprint') != self.model_fingerprint
                           or r.get('original_message_hash') != digest(r['messages']) for r in actors)):
                raise RuntimeError('Native Actor receipts differ from registered task, request or model')
            failure = bool(ep.get('error'))
            budget_failure = failure and verified_budget_failure(ep, actors, program.hash)
            learning_failure = failure and not budget_failure and label == 'learning' and self.protocol in NATIVE_PAIRED_PROTOCOLS
            if failure:
                if not budget_failure and ((label != 'panel' and not learning_failure)
                                           or not candidate_hook_failure(ep, program.hash)):
                    raise RuntimeError('Native task incomplete: ' + str(ep['error']))
                if bank.fingerprint != before['memory_hash'] or ep['generated_memory_write_calls']:
                    raise RuntimeError('Failed candidate changed its private bank')
                if (learning_failure or self.protocol in MIXED_PROTOCOLS) and not (
                        ep['task_id'] == task['id'] and ep['phase'] == label and ep['family'] == task['family']
                        and ep['environment'] == self.environment and ep['seed'] == seed and ep['environment_seed'] == task['seed']
                        and ep['executor'] == native_executor(self.environment) and ep['synthetic'] is False
                        and ep['native_reward_verified'] is False and ep['score'] is None and not ep['memory_hook']['committed']
                        and ep['memory_hash_before'] == ep['memory_hash_after'] == before['memory_hash']):
                    raise RuntimeError('Incomplete binding for a deployed learning Hook failure')
            elif self.environment == 'alfworld':
                _verify_completed(ep, task, label, seed, logical_actor_rows(actors), before, bank)
            else:
                from benchmarks.formal_native import verify_completed
                verify_completed(ep, task, label, seed, actors, before, bank)
        except Exception as exc:
            write(dest/'infrastructure.json', dict(kind=type(exc).__name__, detail=str(exc)))
            raise
        ep_hash = _archive_episode(dest, ep, self.root/'learning' if label == 'learning' and not failure else None)
        if not failure:
            bank.source_log_hash = _prefix(bank.source_log_hash, ep_hash)
        snapshot = bank.export_snapshot()
        evidence, cost = _evidence(ep, before, snapshot, actors, episode_hash=ep_hash)
        row = dict(task_id=task['id'], family=task['family'], phase=label, environment=self.environment,
                   episode_hash=ep_hash, native_score=ep['score'], score=0 if failure else int(ep['score']),
                   status='method_eval_failure' if failure else 'completed', error=ep.get('error'),
                   evidence=evidence, cost=cost)
        if not failure and self.environment != 'alfworld':
            row['metrics'] = ep['metrics']
        if learning_failure:
            row.update(status='deployed_learning_hook_failure', score=None)
        if failure:
            row['candidate_error'] = _candidate_error(ep)
        return dict(row=row, snapshot=snapshot, attempt=dest.name, episode_wire='episode.json',
                    canonical_hash=file_hash(dest/'canonical_episodes.jsonl'), actor_hash=file_hash(ledger))
