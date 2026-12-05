"""Run one engineering batch on an already resident model service."""
from copy import deepcopy
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.util import Finalize
from tempfile import TemporaryDirectory
from threading import Thread
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx

from evomem.common import file_hash
from phase1_codegen.capabilities import LocalModelCapabilities
from phase1_codegen.local_service import verify_model, verify_local_service
from phase1_codegen.tokenization import Tokenizer

from . import native as native_module
from . import roles as roles_module
from . import workflow
from . import coevolution_roles, coevolution_workflow, reviewer_evidence
from . import witness
from .native import BASELINE_SOURCE, Native
from .panel import COEVOLUTION_MIXED_10X60_PROTOCOL, COEVOLUTION_PROTOCOLS, V5_METHOD, MEMORY_PROTOCOLS, V6_PROTOCOL, STORAGE_EVOLUTION_PROTOCOLS, SEQUENTIAL_PROTOCOLS, save_registration
from .roles import INITIAL_STRATEGY, Roles


_worker_native = None


def _exit_with_coordinator():
    # A killed CLI cannot shut down its pool. Stop issuing further Actor requests.
    multiprocessing.parent_process().join()
    os._exit(1)


def _start_candidate_worker(root, cfg, tasks, phase, protocol, expected_native, learning_archive=None, formal_environment=None):
    """Construct the registered environment inside the spawned process."""
    global _worker_native
    if cfg.get('implementation_version') == 'evomemory-v6.2':
        from .v6_release import source_digest
        source_digest()
    Thread(target=_exit_with_coordinator, daemon=True).start()
    with ExitStack() as resources:
        layout = resources.enter_context(TemporaryDirectory(prefix="evomemory-candidate-"))
        tokenizer = Tokenizer(cfg["tokenizer_path"], model_name=cfg["model_name"])
        environment = formal_environment['environment'] if formal_environment else 'alfworld'
        caps = LocalModelCapabilities(root / "capabilities", environment, root / "capability_costs.jsonl",
                                      tokenizer, cfg["model_fingerprint"], cfg["base_url"], phase=phase)
        resources.callback(caps.close)
        native = Native(root / "native", tasks, tokenizer, cfg["model_fingerprint"],
                        base_url=cfg["base_url"], model_name=cfg["model_name"], capabilities=caps,
                        protocol=protocol, runtime_root=layout, learning_archive=learning_archive,
                        actor_parameters=cfg.get("actor_parameters"), context_tokens=cfg["context_tokens"],
                        baseline_alfworld=cfg.get("baseline_alfworld", False),
                        inkling_alfworld_example=cfg.get("inkling_alfworld_example"),
                        formal_environment=formal_environment)
        native.implementation_version = cfg.get('implementation_version')
        resources.callback(native.close)
        # The fingerprint covers the full task manifest, model and capability catalog.
        if native.fingerprint != expected_native:
            raise RuntimeError("Candidate worker differs from the registered native evaluator")
        _worker_native = native
        Finalize(None, resources.pop_all().close, exitpriority=10)


def _evaluate_candidate(job_path, source, memory, tasks, seeds):
    _worker_native.set_job(job_path)
    return _worker_native.evaluate(source, memory, tasks, seeds)


def _v6_evaluate_candidate(job, source, memory, tasks, seeds, stage):
    from .v6_native import V6Native
    return V6Native(_worker_native, _worker_native.learning_archive).evaluate(
        source, memory, tasks, seeds, job=job, stage=stage)


def _v6_evaluate_lane(source, memory, indexed, job, phase, request_hash):
    from .v6_native import V6Native
    return V6Native(_worker_native, _worker_native.learning_archive).run_lane(
        source, memory, indexed, job, phase, request_hash)


def _v6_prepare_candidate(stage, job_path, args):
    from .v6_native import V6Native
    native = V6Native(_worker_native, _worker_native.learning_archive)
    method = native.prepare if stage == "preparation" else native.preflight
    return method(*args, job=job_path)


def _prepare_candidate(stage, job_path, args):
    from .v5_preparation import run_stage
    return run_stage(_worker_native, stage, job_path, args)


class SmokeAdapter(Roles):
    def __init__(self, root, cfg, tokenizer, native, fingerprint):
        super().__init__(root, cfg, tokenizer=tokenizer)
        self.native = native
        self.fingerprint = fingerprint
        self.candidate_workers = cfg.get("candidate_workers", 1)
        self.candidate_pool = None

    def set_job(self, path):
        super().set_job(path)
        self.native.set_job(path)

    def learn(self, *args):
        return self.native.learn(*args)

    def diagnose(self, mechanism, memory, ledger, history):
        evidence = self.native.verified_learning_evidence(ledger)
        return super().diagnose(mechanism, memory, evidence, history)

    def evaluate(self, *args):
        return self.native.evaluate(*args)

    def evaluate_isolated(self, job_path, source, memory, tasks, seeds):
        return self.candidate_pool.submit(_evaluate_candidate, job_path, source, memory, tasks, seeds).result()

    def prepare(self, *args):
        return self.native.prepare(*args)


class CoevolutionAdapter(coevolution_roles.CoevolutionRolesMixin, SmokeAdapter):
    """Native evaluator with independently versioned diagnostic and proposal policies."""

    def set_job(self, path):
        path = Path(path)
        root = self.root.parent / 'batch/jobs'
        if getattr(self, 'protocol', None) == V6_PROTOCOL and (
                any(path.is_relative_to(root / name) for name in
                    ('plans', 'proposals', 'checks', 'self_decisions', 'self_revisions'))):
            Roles.set_job(self, path)
        else:
            super().set_job(path)

    def prepare_v6_isolated(self, stage, job_path, args):
        if stage not in ("preparation", "preflight"):
            raise ValueError("Unknown v6 candidate qualification stage")
        return self.candidate_pool.submit(_v6_prepare_candidate, stage, job_path, args).result()

    def prepare_candidates(self, journal, prepared, records, original, mother_hash, memory, ledger):
        from .v5_preparation import prepare_unique
        prepare_unique(self, journal, prepared, records, original, mother_hash, memory, ledger)

    def prepare_isolated(self, stage, job_path, args):
        from .v5_preparation import run_stage
        if self.candidate_pool is None:
            return run_stage(self.native, stage, job_path, args)
        return self.candidate_pool.submit(_prepare_candidate, stage, job_path, args).result()



def run_smoke(root, cfg, manifest, exercise_pair=False):
    if manifest.get("scope") != "engineering" or manifest.get("protocol") not in (workflow.PROTOCOL, *SEQUENTIAL_PROTOCOLS):
        raise ValueError("Expected a registered engineering panel")
    panels = manifest["panels"]
    if set(panels) != {"learning", "primary", "meta"} or any(len(rows) != 2 for rows in panels.values()):
        raise ValueError("The smoke entry point accepts two tasks per panel")
    if any(Path(t["archive_member"]).parts[1] != "train" for tasks in panels.values() for t in tasks):
        raise ValueError("Engineering smoke tasks must come from the training archive")
    all_tasks = [task for tasks in panels.values() for task in tasks]
    with open_stage(root, cfg, manifest, all_tasks, exercise_pair) as adapter:
        state = initial_state()
        return workflow.run_batch(root / "batch", state=state, panels=panels, adapter=adapter, protocol=manifest["protocol"],
                                  seed=manifest["seed"], force_pair=exercise_pair,
                                  budget={"episodes": 26, "infrastructure_attempts": 2})


def initial_state(arm=None):
    state = dict(mechanism=BASELINE_SOURCE, evolver=deepcopy(INITIAL_STRATEGY), memory={}, ledger=[], history=[])
    if arm is not None:
        if arm not in coevolution_workflow.ARM_COMPONENTS:
            raise ValueError(f"Unknown co-evolution arm: {arm}")
        state.update(arm=arm, reviewer=deepcopy(coevolution_roles.INITIAL_REVIEWER))
    return state


def _interactive_configuration(cfg, manifest):
    from evomem.common import read

    local = cfg.get('interactive')
    if not isinstance(local, dict) or set(local) != {'frozen_table', 'settings', 'actor_profile'}:
        raise ValueError('Interactive v6 requires the frozen table, local environment settings and Actor profile')
    table = Path(local['frozen_table']).resolve()
    if file_hash(table) != manifest['frozen_sha256']:
        raise ValueError('Interactive frozen source differs from the registered table')
    registration = read(table)
    environment = manifest['environment']
    if registration['environment'] != environment or registration['seed'] != manifest['seed']:
        raise ValueError('Interactive environment or seed differs from the registered table')
    if manifest['scope'] == 'formal':
        from .v6_environment_panel import _task

        expected = [_task(environment, row, registration['actor_seeds'][row['id']], True,
                          registration.get('goal_count'))[0] for row in registration['evaluation']]
        if expected != manifest['final']:
            raise ValueError('Interactive formal tasks, order or Actor seeds differ from the frozen source')
    return dict(environment=environment, registration=registration, settings=local['settings'],
                actor_profile=local['actor_profile'])


@contextmanager
def open_stage(root, cfg, manifest, tasks, exercise_pair=False, *, learning_archive=None, shared_evolution_memory=(), arm=None,
               frozen=False):
    coevolving = manifest.get("protocol") in COEVOLUTION_PROTOCOLS
    if coevolving != (arm is not None) or (coevolving and arm not in coevolution_workflow.ARM_COMPONENTS):
        raise ValueError("The registered campaign protocol and experimental arm do not match")
    is_v6 = manifest.get("protocol") == V6_PROTOCOL
    implementation = manifest.get('implementation_version') if is_v6 else None
    if is_v6:
        from .v6_panel import validate_manifest
        validate_manifest(manifest)
    elif coevolving:
        from .coevolution_panel import validate_coevolution_manifest
        validate_coevolution_manifest(manifest)
    workers = cfg.get("candidate_workers", 1)
    if frozen:
        workers = cfg.get("frozen_workers", workers)
    if type(workers) is not int or workers < 1:
        raise ValueError("candidate_workers must be a positive integer")
    retain_parent = cfg.get("retain_parent_on_memory_tie", False)
    if type(retain_parent) is not bool or (retain_parent and manifest["protocol"] not in MEMORY_PROTOCOLS):
        raise ValueError("Retaining the parent on memory ties requires a v5 co-evolution protocol")
    environment = manifest.get('environment', 'alfworld') if is_v6 else 'alfworld'
    formal_environment = None
    if environment == 'alfworld':
        from scripts.alma_feasibility import LEGACY, META

        if (file_hash(LEGACY / "downloads/alfworld-tw-0.4.2.zip") != manifest["games_sha256"]
                or file_hash(META) != manifest["metadata_sha256"]):
            raise ValueError("ALFWorld archive identity changed since panel preparation")
    else:
        formal_environment = _interactive_configuration(cfg, manifest)
    root = Path(root).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    checkpoint = verify_model()
    with httpx.Client(trust_env=False, timeout=15) as client:
        identity = verify_local_service(cfg["base_url"], client, model_name=cfg["model_name"],
                                        model_path=cfg["tokenizer_path"])
        models = client.get(cfg["base_url"] + "/models")
        models.raise_for_status()
        row = next(row for row in models.json()["data"] if row["id"] == cfg["model_name"])
        if type(row.get("max_model_len")) is not int or row["max_model_len"] < cfg["context_tokens"]:
            raise ValueError("Registered model context does not fit the advertised service")
        # vLLM regenerates the model card's created timestamp on each request.
        # Freeze stable advertised identity and capacity so a client can resume.
        identity.pop("models_response_hash")
        identity["max_model_len"] = row["max_model_len"]
    model_hash = workflow.digest(checkpoint)
    cfg = dict(cfg, model_fingerprint=model_hash, seed=manifest["seed"])
    if implementation:
        cfg['implementation_version'] = implementation
    tokenizer = Tokenizer(cfg["tokenizer_path"], model_name=cfg["model_name"])
    dependencies = dict(model_identity=identity, checkpoint_hash=model_hash,
                        panel_hash=workflow.digest(manifest), context_tokens=cfg["context_tokens"],
                        software={name: file_hash(path) for name, path in {
                            "roles": roles_module.__file__, "workflow": workflow.__file__,
                            "native": native_module.__file__, "witness": witness.__file__, "runner": __file__
                        }.items()}, forced_engineering=exercise_pair,
                        model_config_hash=workflow.digest(cfg), role_limits=roles_module.ROLE_SETTINGS,
                        optional_models=os.environ.get("EVOMEMORY_ENABLE_OPTIONAL_MODELS", "1"))
    if coevolving:
        dependencies["role_limits"] = CoevolutionAdapter.role_settings
        dependencies["arm"] = arm
        dependencies["software"].update(coevolution_roles=file_hash(coevolution_roles.__file__),
                                        coevolution_workflow=file_hash(coevolution_workflow.__file__),
                                        reviewer_evidence=file_hash(reviewer_evidence.__file__))
    if manifest["protocol"] in MEMORY_PROTOCOLS:
        from .v5_roles import V5_ROLE_SETTINGS
        from .v5_groups import STRICT_SELECTION_RULE
        dependencies["role_limits"] = {**dependencies["role_limits"], **V5_ROLE_SETTINGS}
        from . import v5_self_role
        dependencies["self_role_output_budget"] = v5_self_role.WINDOW_POLICY
        from . import v5_role_facts, candidate_behavior, comparison
        from phase1_codegen import alfworld_goal
        dependencies["alfworld_goal_contract"] = alfworld_goal.GOAL_CONTRACT
        dependencies["software"][alfworld_goal.__name__] = file_hash(alfworld_goal.__file__)
        dependencies["candidate_behavior_version"] = candidate_behavior.VERSION
        dependencies["software"].update({m.__name__: file_hash(m.__file__) for m in (comparison, candidate_behavior)})
        dependencies["implementation_version"] = "evomemory-v5.4.1"
        dependencies["development_evidence_version"] = v5_role_facts.VERSION
        dependencies["role_output_contract"] = v5_self_role.ROLE_OUTPUT_CONTRACT
        dependencies["role_corrections_per_role_per_round"] = v5_self_role.ROLE_CORRECTIONS_PER_ROUND
        dependencies["method"] = "evomemory-v6" if is_v6 else V5_METHOD[manifest["protocol"]]
        dependencies["selection_rule"] = STRICT_SELECTION_RULE
        package = Path(__file__).parent
        if manifest["protocol"] in STORAGE_EVOLUTION_PROTOCOLS:
            from phase1_codegen.roles import evolver as memory_author
            from phase1_codegen import hooks, memory, storage_budget
            from .v51_resource_repair import BRANCH_REPAIR_RULE
            from .v5_panel import storage_evolution_policy
            dependencies["storage_evolution"] = storage_evolution_policy() if is_v6 else manifest["storage_evolution"]
            dependencies["storage_repair_rule"] = BRANCH_REPAIR_RULE
            dependencies["software"].update({m.__name__: file_hash(m.__file__)
                                             for m in (hooks, memory, storage_budget, memory_author)})
            dependencies["software"].update({p.stem: file_hash(p) for p in sorted(package.glob("v51_*.py"))})
        dependencies["software"].update({p.stem: file_hash(p) for p in sorted(package.glob("v5_*.py"))})
        if is_v6:
            from . import family_replay
            from .v6_workflow import IMPLEMENTATION_VERSION
            from phase1_codegen import isolation, replay_worker
            dependencies["software"].update({m.__name__: file_hash(m.__file__) for m in (isolation, replay_worker)})
            dependencies["implementation_version"] = implementation or IMPLEMENTATION_VERSION
            dependencies["v6_scheduling"] = {"native": "family-lanes-when-spare-workers",
                                             "roles": "branch-and-component-parallel"}
            dependencies["v6_scheduling"]["family_replay_workers"] = family_replay.configured_workers()
            dependencies["software"]["family_replay"] = file_hash(family_replay.__file__)
            if "frozen_workers" in cfg:
                dependencies["v6_scheduling"]["stage_workers"] = workers
            dependencies["selection_rule"] = "screen_at_least_parent_confirm_strict_and_independent"
            dependencies["software"].update({p.stem: file_hash(p) for p in sorted(package.glob("v6_*.py"))})
            if implementation == 'evomemory-v6.2':
                from .role_grammar import MAX_WHITESPACE, XGRAMMAR_VERSION
                from .v6_release import source_digest
                dependencies["development_evidence_version"] = v5_role_facts.SCOPED_VERSION
                dependencies["role_wire_grammar"] = dict(backend='xgrammar', version=XGRAMMAR_VERSION,
                                                         max_external_whitespace=MAX_WHITESPACE)
                dependencies["source_tree_sha256"] = source_digest()
                dependencies["selection_rule"] = manifest['independent_review']['rule']
                dependencies["software"].update({p.stem: file_hash(p) for p in sorted(package.glob("v62_*.py"))})
        if cfg.get("inquiry_mode"):
            dependencies["inquiry_mode"] = cfg["inquiry_mode"]
    if shared_evolution_memory:
        dependencies["shared_evolution_memory_hash"] = workflow.digest(shared_evolution_memory)
    # Store a JSON-normalized value so tuple-valued sampling settings compare on recovery.
    import json
    with ExitStack() as resources:
        phase = 'rsi_engineering' if manifest['scope'] == 'engineering' else 'rsi_formal'
        caps = LocalModelCapabilities(root / 'capabilities', environment, root / 'capability_costs.jsonl',
                                      tokenizer, model_hash, cfg['base_url'], phase=phase)
        resources.callback(caps.close)
        cfg["model_catalog"] = caps.describe()
        native = Native(root / 'native', tasks, tokenizer, model_hash, base_url=cfg["base_url"],
                        model_name=cfg["model_name"], capabilities=caps, learning_archive=learning_archive,
                        protocol=manifest["protocol"], actor_parameters=cfg.get("actor_parameters"),
                        context_tokens=cfg["context_tokens"], baseline_alfworld=cfg.get("baseline_alfworld", False),
                        inkling_alfworld_example=cfg.get("inkling_alfworld_example"),
                        formal_environment=formal_environment)
        native.implementation_version = implementation
        resources.callback(native.close)
        dependencies.update(capability_fingerprint=caps.fingerprint, native_fingerprint=native.fingerprint)
        runtime = root / "runtime.json"
        dependencies = json.loads(workflow.canonical(dependencies))
        registered = dependencies
        public_recovery = root / 'public-packet-recovery.json'
        recovery = root / "evidence-recovery.json"
        if public_recovery.is_file():
            from .panel import V52_FORMAL
            before = workflow._read(runtime)
            binding = workflow._read(public_recovery)
            changed = {'roles', 'runner'}
            if (manifest['protocol'] != V52_FORMAL or arm != 'D' or root.parent.name != arm
                    or cfg['model_name'] != 'gemma4-31b' or 'explore' not in cfg.get('inquiry_mode', ())
                    or binding != {'stage': root.name, 'previous_runtime_hash': workflow.digest(before),
                                   'software': {k: dependencies['software'][k] for k in changed}}
                    or before != dict(dependencies, software={
                        k: before['software'][k] if k in changed else v for k, v in dependencies['software'].items()
                    })):
                raise ValueError('Public packet recovery changed the registered execution environment')
            save_registration(root / 'runtime-public-packet-recovery.json', dependencies)
            registered = before
        elif recovery.is_file():
            before = workflow._read(runtime)
            binding = workflow._read(recovery)
            changed = {"roles", "runner"}
            if (manifest["protocol"] != COEVOLUTION_MIXED_10X60_PROTOCOL or arm != "D"
                    or root.name != "evolution-01" or root.parent.name != arm
                    or binding != {"previous_runtime_hash": workflow.digest(before),
                                   "software": {k: dependencies["software"][k] for k in changed}}
                    or before != dict(dependencies, software={
                        k: before["software"][k] if k in changed else v
                        for k, v in dependencies["software"].items()
                    })):
                raise ValueError("Evidence recovery changed the registered execution environment")
            save_registration(root / "runtime-evidence-recovery.json", dependencies)
            registered = before
        save_registration(runtime, registered)
        adapter_type = CoevolutionAdapter if coevolving else SmokeAdapter
        adapter = adapter_type(root, cfg, tokenizer, native, workflow.digest(registered))
        adapter.implementation_version = implementation
        adapter.candidate_workers = workers
        if coevolving:
            adapter.v5_enabled = manifest["protocol"] in MEMORY_PROTOCOLS
            adapter.development_facts = adapter.v5_enabled
            adapter.role_output_contract = registered.get("role_output_contract")
            adapter.retain_parent_on_memory_tie = retain_parent
            adapter.arm = arm
            if formal_environment:
                adapter.registered_families = tuple(manifest['families'])
            adapter.protocol = manifest["protocol"]
            adapter.inquiry_round_size = len(manifest["bootstrap"] if is_v6 else manifest["batches"][0]["learning"])
            adapter.registered_batches = tuple(workflow.digest(batch) for batch in (manifest["rounds"] if is_v6 else manifest["batches"]))
        adapter.shared_evolution_memory = tuple(shared_evolution_memory)
        resources.callback(adapter.close)
        if workers > 1:
            adapter.candidate_pool = resources.enter_context(ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=_start_candidate_worker,
                initargs=(root, cfg, tasks, phase, manifest["protocol"], native.fingerprint, native.learning_archive,
                          formal_environment)))
        yield adapter
