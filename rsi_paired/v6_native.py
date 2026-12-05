"""Run and publish whole sequential ALFWorld branches under the v6 protocol."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from evomem.common import file_hash
from phase1_codegen.program import Program, WORKER
from phase1_codegen.replay_worker import preload_replay_worker
from .native import _prefix, native_executor, verify_formal_metrics
from .panel import save_registration
from .v5_preparation import pressure_test
from .workflow import _read, _sync_directory, digest


def _freeze(path, value):
    save_registration(path, value)
    _sync_directory(path.parent)


def _identity(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('Invalid v6 archive identity')
    return value


def _archive(path, target, expected):
    """Install verified exact event bytes; an interrupted copy cannot expose a partial file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(path, target)
        except FileExistsError:
            pass
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                try:
                    with path.open('rb') as source:
                        shutil.copyfileobj(source, tmp)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    try:
                        os.link(tmp.name, target)
                    except FileExistsError:
                        pass
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
    if file_hash(target) != expected:
        raise ValueError('Published native episode bytes changed')


def _task_bindings(tasks, seeds):
    if not tasks or len(tasks) != len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError('Each native branch requires one registered seed per task')
    bindings = []
    for t, s in zip(tasks, seeds):
        binding = dict(task=digest(t), id=t['id'], family=t['family'], seed=s)
        env = t.get('environment', 'alfworld')
        if env != 'alfworld':
            native_executor(env)
            binding.update(environment=env, environment_seed=t['seed'])
        bindings.append(binding)
    return bindings


def _transaction(native_root, identity, request, request_hash, index, before, previous_prefix, native_row):
    """Verify the original per-task cache binding, independent canonical trace and Actor ledger."""
    item = request['tasks'][index]
    environment = request.get('environment', 'alfworld')
    executor = native_executor(environment)
    if item.get('environment', 'alfworld') != environment:
        raise ValueError('Native transaction request mixes environments')
    phase = 'learning' if request['stage'] == 'boot' else 'panel'
    directory = native_root / 'episodes' / _identity(identity)
    expected = dict(version=2, evaluator=request['native'], source=request['program_hash'],
                    initial=before, task=item['task'], seed=item['seed'], scope=phase,
                    panel=request_hash, index=index, job=request['job'])
    if environment != 'alfworld':
        expected['environment'] = environment
    rejected_boot = native_row['status'] == 'deployed_learning_hook_failure'
    receipt_path = directory / ('learning_failure.json' if rejected_boot else 'complete.json')
    record = _read(receipt_path)
    result = record['result']
    if (digest(expected) != identity or record['binding'] != expected
            or record['result_hash'] != digest(result) or result['row'] != native_row
            or native_row['phase'] != phase or native_row['family'] != item['family']
            or native_row['task_id'] != item['id'] or native_row['environment'] != environment
            or result['episode_wire'] != 'episode.json'
            or not re.fullmatch(r'attempt-[0-9]+', result['attempt'])):
        raise ValueError('Branch transaction differs from its native receipt')
    attempt = directory / result['attempt']
    wire = attempt / 'episode.json'
    raw = wire.read_bytes()
    if (hashlib.sha256(raw).hexdigest() != _identity(native_row['episode_hash'])
            or file_hash(attempt / 'canonical_episodes.jsonl') != result['canonical_hash']
            or file_hash(attempt / 'actor.jsonl') != result['actor_hash']):
        raise ValueError('Native transaction archive changed before publication')
    ep = json.loads(raw)
    committed = native_row['status'] == 'completed'
    if (ep['task_id'] != item['id'] or ep['phase'] != phase or ep['family'] != item['family']
            or ep['environment'] != environment or ep['seed'] != item['seed']
            or (environment != 'alfworld' and (ep['executor'] != executor or ep['environment_seed'] != item['environment_seed']))
            or ep['program_hash'] != request['program_hash'] or ep['error'] != native_row['error']
            or ep['score'] != native_row['native_score'] or ep['native_reward_verified'] is not committed
            or ep['memory_hook']['committed'] is not committed or bool(ep['error']) == committed
            or (committed and (ep['score'] not in (0, 1) or native_row['score'] != ep['score']))
            or (not committed and (ep['score'] is not None or native_row['score'] != (None if rejected_boot else 0)))):
        raise ValueError('Native row differs from the registered transaction or its scored outcome')
    if committed and environment != 'alfworld' and not verify_formal_metrics(ep, native_row):
        raise ValueError('Native metrics disagree with the registered terminal grader')
    if not committed:
        expected_status = 'deployed_learning_hook_failure' if phase == 'learning' else 'method_eval_failure'
        if ep.get('error') == 'OutputTruncated' and ep.get('actor_output_failures'):
            from evomem.inkling_alfworld import verified_budget_failure
            with (attempt / 'actor.jsonl').open() as stream:
                actors = [row for line in stream if (row := json.loads(line)).get('role') == 'actor']
            if not verified_budget_failure(ep, actors, request['program_hash']):
                raise ValueError('Unverified Actor output penalty in the learning ledger')
            expected_status = 'method_eval_failure'
        if native_row['status'] != expected_status:
            raise ValueError('Only verified native outcomes can enter the learning ledger')
    snapshot = result['snapshot']
    after = snapshot['snapshot_hash']
    expected_prefix = _prefix(previous_prefix, native_row['episode_hash']) if committed else previous_prefix
    if ((not committed and after != before) or snapshot['source_log_hash'] != expected_prefix
            or snapshot['program_hash'] != request['program_hash']
            or digest({k: v for k, v in snapshot.items() if k != 'snapshot_hash'}) != after):
        raise ValueError('Invalid native transaction snapshot or rollback')
    row = dict(native_row, phase='learning', native_phase=phase, original_phase=request['stage'],
               committed=committed, program_hash=request['program_hash'],
               snapshot_before=before, snapshot_after=after, native_receipt=identity)
    return row, wire


def _verified(branch, job, native_root, fingerprint, *, stage, tasks=None, seeds=None,
              source=None, memory=None, mechanism_key=None, empty_initial=None):
    job = Path(job).resolve()
    native_root = Path(native_root).resolve()
    request = _read(job / 'branch-request.json')
    completion = _read(job / 'branch-complete.json')
    request_hash = digest(request)
    if (stage not in ('boot', 'screen', 'revalidation', 'independent', 'final') or request['stage'] != stage
            or branch['stage'] != stage or request['version'] != 'v6-sequential-branch-1'
            or request['native'] != fingerprint or request_hash != branch['request_hash']
            or completion['request_hash'] != request_hash or digest(branch) != completion['branch_hash']):
        raise ValueError('Native branch differs from its sealed evaluation request or completion')
    origin = Path(request['job'])
    if origin != job:
        # Offline audit may inspect a byte-identical copy under a new run directory.
        relative = job.relative_to(native_root.parent)
        if relative.parts[:2] != ('batch', 'jobs') or origin.parts[-len(relative.parts):] != relative.parts:
            raise ValueError('Native branch was bound to a different original job')
    if mechanism_key is not None and (mechanism_key != origin.parent.name
                                      or request.get('mechanism_key', mechanism_key) != mechanism_key):
        raise ValueError('Native branch belongs to a different locked mechanism')
    if source is not None and request['program_hash'] != Program(source).hash:
        raise ValueError('Native branch ran a different source')
    if memory is not None:
        if source is not None:
            key = digest([source, memory])
            if request.get('mechanism_key', key) != key or (mechanism_key is not None and mechanism_key != key):
                raise ValueError('Native branch started from a different mechanism or prepared memory')
        if (request['initial'] != {f: s['snapshot_hash'] for f, s in memory.items()}
                or request['learning_prefix'] != {f: s['source_log_hash'] for f, s in memory.items()}):
            raise ValueError('Native branch started from a different mechanism or prepared memory')
    if empty_initial is not None and empty_initial != request['empty_initial']:
        raise ValueError('Native branch used a different empty family bank')
    if tasks is not None and request['tasks'] != _task_bindings(tasks, seeds):
        raise ValueError('Native branch ran different tasks, order or seeds')
    if stage in ('boot', 'final') and request['initial']:
        raise ValueError('Bootstrap and frozen evaluation require empty starting memory')
    current = dict(request['initial'])
    chains = dict(request['learning_prefix'])
    transactions = []
    for i, (item, row, identity) in enumerate(zip(request['tasks'], branch['rows'], completion['receipts'], strict=True)):
        family = item['family']
        before = current.get(family)
        if before is None:
            before = request['empty_initial'][family]
        previous_prefix = chains.get(family, digest([]))
        entry, wire = _transaction(native_root, identity, request, request_hash, i, before, previous_prefix, row)
        if entry['committed']:
            current[family] = entry['snapshot_after']
            chains[family] = _prefix(previous_prefix, row['episode_hash'])
        transactions.append((entry, wire))
    for bank in branch['memory'].values():
        if bank['snapshot_hash'] != digest({k: v for k, v in bank.items() if k != 'snapshot_hash'}):
            raise ValueError('Invalid terminal bank snapshot hash')
    if current != {f: s['snapshot_hash'] for f, s in branch['memory'].items()}:
        raise ValueError('Terminal banks differ from their native transactions')
    return request, completion, transactions, chains


def verify_saved_branch(branch, *, job, native_root, fingerprint, tasks, seeds, stage,
                        mechanism_key=None, source=None, memory=None):
    """Verify a sealed branch against the registration without constructing ALMA or calling a model."""
    _, completion, _, _ = _verified(branch, job, native_root, fingerprint, stage=stage, tasks=tasks,
                                    seeds=seeds, source=source, memory=memory, mechanism_key=mechanism_key)
    return tuple(completion['receipts'])


class V6Native:
    """The coordinator selects a branch. Only its sealed, ordered transactions enter the ledger."""

    def __init__(self, native, archive_root):
        self.native = native
        self.archive = Path(archive_root).resolve()
        self._token_lock = Lock()
        native.v6 = self

    def boot(self, source, tasks, seeds, *, job):
        return self._run(source, {}, tasks, seeds, job, 'boot')

    def evaluate(self, source, memory, tasks, seeds, *, job, stage='screen', family_pool=None):
        if stage not in ('screen', 'revalidation', 'independent', 'final'):
            raise ValueError('Unknown v6 evaluation stage')
        if stage == 'final' and memory:
            raise ValueError('Frozen evaluation requires empty starting memory')
        return self._run(source, memory, tasks, seeds, job, stage, family_pool=family_pool)

    def _empty_initial(self, program, memory, tasks):
        families = {task['family'] for task in tasks}
        with self._token_lock:
            return {family: self.native._bank(program, {}, family).export_snapshot()['snapshot_hash']
                    for family in sorted(families.difference(memory))}

    def _run(self, source, memory, tasks, seeds, job, stage, *, family_pool=None):
        registered_tasks = _task_bindings(tasks, seeds)
        self.native.engine.check_tasks(tasks)
        environment = getattr(self.native, 'environment', 'alfworld')
        if any(t.get('environment', 'alfworld') != environment for t in tasks):
            raise ValueError('v6 branch contains tasks from a different environment')
        if stage != 'final':
            splits = (Path(t['archive_member']).parts[1] if environment == 'alfworld' else t['split'] for t in tasks)
            if any(split != 'train' for split in splits):
                raise ValueError('v6 development can consume only the registered training stream')
        path = Path(job).resolve()
        program = Program(source)
        request = dict(version='v6-sequential-branch-1', job=str(path), stage=stage,
                       native=self.native.fingerprint, program_hash=program.hash, mechanism_key=digest([source, memory]),
                       initial={f: s['snapshot_hash'] for f, s in memory.items()},
                       learning_prefix={f: s['source_log_hash'] for f, s in memory.items()},
                       tasks=registered_tasks)
        if environment != 'alfworld':
            request['environment'] = environment
        request['empty_initial'] = self._empty_initial(program, memory, tasks)
        if family_pool is not None:
            request['schedule'] = 'family-parallel-v1'
        request_hash = digest(request)
        _freeze(path / 'branch-request.json', request)
        phase = 'learning' if stage == 'boot' else 'panel'
        indexed = [(index, task, seed) for index, (task, seed) in enumerate(zip(tasks, seeds, strict=True))]
        if family_pool is None:
            current, results = self.run_lane(source, memory, indexed, path, phase, request_hash)
        else:
            from .runner import _v6_evaluate_lane
            lanes = {}
            for item in indexed:
                lanes.setdefault(item[1]['family'], []).append(item)
            futures = [
                family_pool.submit(_v6_evaluate_lane, source, {f: memory[f]} if f in memory else {},
                                   lane, path, phase, request_hash)
                for f, lane in lanes.items()
            ]
            current, results = dict(memory), []
            for future in futures:
                bank, rows = future.result()
                current.update(bank)
                results.extend(rows)
            results.sort(key=lambda item: item[0])
        if [item[0] for item in results] != list(range(len(tasks))):
            raise ValueError('Native evaluation did not return every registered task exactly once')
        branch = dict(stage=stage, request_hash=request_hash, rows=[row for _, row, _ in results], memory=current)
        receipts = [receipt for _, _, receipt in results]
        _freeze(path / 'branch-complete.json', dict(request_hash=request_hash, branch_hash=digest(branch),
                                                    receipts=receipts))
        return branch

    def run_lane(self, source, memory, indexed, job, phase, request_hash):
        """Run one sequential stream with the branch's original task indices and seeds."""
        self.native.set_job(job)
        program = Program(source)
        results = []
        for index, task, seed in indexed:
            memory, row, receipt = self.native._episode(program, memory, task, seed, phase,
                                                        request_hash, index, with_receipt=True)
            results.append((index, row, receipt))
        return memory, results

    def verify_branch(self, branch, *, job, source, memory, tasks, seeds, stage):
        """Read back every native row and bind the live coordinator's exact pre-screen input."""
        self.native.engine.check_tasks(tasks)
        program = Program(source)
        empty = self._empty_initial(program, memory, tasks)
        _, completion, _, _ = _verified(branch, job, self.native.root, self.native.fingerprint, stage=stage,
                                        tasks=tasks, seeds=seeds, source=source, memory=memory, empty_initial=empty)
        return tuple(completion['receipts'])

    def publish(self, branch, *, job):
        stage = branch['stage']
        if stage not in ('boot', 'revalidation'):
            raise ValueError('Only the full sealed bootstrap or revalidation branch can be published')
        request, completion, transactions, chains = _verified(branch, job, self.native.root,
                                                             self.native.fingerprint, stage=stage)
        entries = []
        for entry, wire in transactions:
            identity = entry['episode_hash']
            _archive(wire, self.archive / 'episodes' / (identity + '.json'), identity)
            entries.append(entry)
        _sync_directory(self.archive / 'episodes')
        pub = dict(version='v6-whole-branch-publication-1', stage=stage, request_hash=digest(request),
                   program_hash=request['program_hash'], branch_hash=completion['branch_hash'],
                   initial_prefix=request['learning_prefix'], terminal_prefix=chains,
                   terminal_hash=digest(branch['memory']), entries=[digest(e) for e in entries])
        if 'environment' in request:
            pub['environment'] = request['environment']
        key = digest(pub)
        _freeze(self.archive / 'publications' / (key + '.json'), pub)
        _sync_directory(self.archive)
        return [dict(e, publication=key, position=i) for i, e in enumerate(entries)]

    def _publication(self, key):
        pub = _read(self.archive / 'publications' / (_identity(key) + '.json'))
        if (digest(pub) != key or pub['version'] != 'v6-whole-branch-publication-1'
                or pub['stage'] not in ('boot', 'revalidation')
                or pub.get('environment', 'alfworld') != getattr(self.native, 'environment', 'alfworld')):
            raise ValueError('Changed or ineligible learning branch publication')
        return pub

    @staticmethod
    def _check_entry(row, pub):
        index = row['position']
        if (type(index) is not int or not 0 <= index < len(pub['entries'])
                or row['original_phase'] != pub['stage'] or row['program_hash'] != pub['program_hash']
                or row['phase'] != 'learning'
                or digest({k: v for k, v in row.items() if k not in ('publication', 'position')}) != pub['entries'][index]):
            raise ValueError('Learning entry differs from its published transaction')

    def _check_ledger(self, ledger):
        seen = set()
        chains = {}
        offset = 0
        last = None
        while offset < len(ledger):
            key = ledger[offset]['publication']
            pub = self._publication(key)
            entries = pub['entries']
            if not entries or pub['stage'] != ('boot' if offset == 0 else 'revalidation'):
                raise ValueError('Learning requires bootstrap followed by ordered whole revalidation branches')
            if chains != pub['initial_prefix']:
                raise ValueError('Published branch did not start from the preceding formal learning prefix')
            if offset + len(entries) > len(ledger):
                raise ValueError('Incomplete published learning branch')
            for index, row in enumerate(ledger[offset:offset + len(entries)]):
                if row['publication'] != key or row['position'] != index or row['task_id'] in seen:
                    raise ValueError('Repeated, reordered or spliced learning branch')
                self._check_entry(row, pub)
                seen.add(row['task_id'])
                if row['committed']:
                    family = row['family']
                    chains[family] = _prefix(chains.get(family, digest([])), row['episode_hash'])
            if chains != pub['terminal_prefix']:
                raise ValueError('Published terminal prefix disagrees with its committed transactions')
            offset += len(entries)
            last = pub
        return last

    def published_episode(self, row):
        pub = self._publication(row['publication'])
        self._check_entry(row, pub)
        key = _identity(row['episode_hash'])
        raw = (self.archive / 'episodes' / (key + '.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != key:
            raise ValueError('Published episode content hash changed')
        ep = json.loads(raw)
        committed = row['committed']
        if (ep['task_id'] != row['task_id'] or ep['family'] != row['family'] or ep['environment'] != pub.get('environment', 'alfworld')
                or row['environment'] != ep['environment'] or ep['phase'] != row['native_phase'] or ep['program_hash'] != row['program_hash']
                or ep['native_reward_verified'] is not committed or ep['memory_hook']['committed'] is not committed
                or ep['score'] != row['native_score'] or bool(ep['error']) == committed):
            raise ValueError('Published ledger disagrees with original native execution')
        if committed and ep['environment'] != 'alfworld' and not verify_formal_metrics(ep, row):
            raise ValueError('Published learning episode metrics differ from host grade')
        return ep

    def verified_learning_evidence(self, ledger):
        self._check_ledger(ledger)
        return [dict(row, program_hash=self.published_episode(row)['program_hash']) for row in ledger]

    def prepare(self, source, mother_source, mother_memory, ledger, *, job):
        last = self._check_ledger(ledger)
        if last is not None and (last['program_hash'] != Program(mother_source).hash
                                 or last['terminal_hash'] != digest(mother_memory)):
            raise ValueError('Mother must inherit the published branch terminal memory and code')
        committed = [row for row in ledger if row['committed']]
        boundaries = {i for i in range(1, len(committed)) if committed[i-1]['publication'] != committed[i]['publication']}
        from .family_replay import configured_workers
        workers = configured_workers()
        options = {'replay_workers': workers} if workers > 1 else {}
        with preload_replay_worker(WORKER):
            return self.native.prepare(source, mother_source, mother_memory, committed, metrics_dir=Path(job),
                                       resume_after=boundaries, **options)

    def preflight(self, source, prepared, ledger, *, job):
        self._check_ledger(ledger)
        with preload_replay_worker(WORKER):
            return pressure_test(self.native, source, prepared, [r for r in ledger if r['committed']])
