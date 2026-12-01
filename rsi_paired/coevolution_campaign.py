"""Isolated optimizer arms on paired development and frozen evaluation panels."""
from pathlib import Path
import subprocess
import sys

from .campaign import _checked_state, _link_learning, _native_evaluation_key, _native_panel
from .coevolution_panel import validate_coevolution_manifest
from .comparison import candidate_differences
from .family_campaign import _configuration, _final_comparison, _round_name, _round_receipt
from .panel import COEVOLUTION_MIXED_10X60_PROTOCOL, V5_FORMAL_PROTOCOLS, V5_SMOKE_PROTOCOLS, save_registration
from .runner import initial_state, open_stage
from .workflow import _lock, _read, _seed, digest, run_batch

ARMS = ('A', 'B', 'C', 'D')


def _framework(state):
    return {key: state[key] for key in ('mechanism', 'reviewer', 'evolver')}


def _bound_round(arm_root, manifest, arm, index):
    """Check the audited completion seal and the checkpoint for this arm and registration."""
    stage = arm_root / _round_name(index)
    commit = _read(stage / 'batch/commit.json')
    state = commit['state']
    registration = _read(stage / 'batch/registration.json')
    learning_tasks = [t for batch in manifest['batches'][:index + 1] for t in batch['learning']]
    if manifest.get('family') == 'mixed' and (set(state['memory']) != set(manifest['families']) or
            [row['family'] for row in state['ledger']] != [t['family'] for t in learning_tasks]):
        raise ValueError('Mixed checkpoint has a missing family bank or a changed learning stream')
    learning = [t['id'] for t in learning_tasks]
    if (state.get('arm') != arm or commit['state_hash'] != digest(state)
            or [row['task_id'] for row in state['ledger']] != learning
            or len(state['history']) != index + 1
            or _read(stage / 'complete.json') != _round_receipt(stage, state)
            or registration['protocol'] != manifest['protocol']
            or registration['budget'] != manifest['budget']['per_round']
            or registration['panels'] != manifest['batches'][index]
            or registration['panel_hash'] != digest(manifest['batches'][index])):
        raise ValueError('Round checkpoint differs from its completed arm, games or registration')
    return state


def model_configuration_path(root, manifest, cfg):
    base = root / 'configuration.json'
    revised = root / 'configuration-evidence-recovery.json'
    native_recovery = root / 'configuration-native-recovery.json'
    final_extension = root / 'configuration-all-arms-final.json'
    primary_report_recovery = root / 'configuration-primary-report-recovery.json'
    public_packet_recovery = root / 'configuration-public-packet-recovery.json'
    role_audit_recovery = root / 'configuration-role-audit-recovery.json'
    if public_packet_recovery.is_file() and (cfg.get('model_name') != 'gemma4-31b'
                                            or 'explore' not in cfg.get('inquiry_mode', ())):
        raise ValueError('Public packet recovery requires the registered Gemma exploration campaign')
    previous = base
    for path, allowed in (
        (revised, {'roles.py', 'runner.py', 'coevolution_campaign.py'}),
        (native_recovery, {'coevolution_campaign.py'}),
        (final_extension, {'coevolution_campaign.py'}),
        (primary_report_recovery, {'comparison.py', 'coevolution_campaign.py'}),
        (public_packet_recovery, {'roles.py', 'runner.py', 'audit.py', 'coevolution_campaign.py'}),
        (role_audit_recovery, {'coevolution_audit.py', 'coevolution_campaign.py'}),
    ):
        if not path.exists():
            continue
        old, new = _read(previous), _read(path)
        if (manifest.get('family') != 'mixed'
                or old['source_hashes'].keys() != new['source_hashes'].keys()
                or old != dict(new, code_commit=old['code_commit'], source_hashes={
                    k: old['source_hashes'][k] if k in allowed else v for k, v in new['source_hashes'].items()
                })):
            raise ValueError(f'Unapproved campaign implementation change in {path.name}')
        previous = path
    if previous != base and _read(previous) != _configuration(cfg):
        raise ValueError('Current source differs from the registered campaign migration')
    return previous


def _check_model_root(root, manifest, cfg):
    if (_read(root / 'registration.json') != manifest or
            _read(model_configuration_path(root, manifest, cfg)) != _configuration(cfg)):
        raise ValueError('Model source, registration or configuration changed')


def _run_round(model_root, cfg, manifest, arm, index):
    arm_root = model_root / arm
    stage = arm_root / _round_name(index)
    start = initial_state(arm=arm) if index == 0 else _bound_round(arm_root, manifest, arm, index - 1)
    save_registration(stage / 'batch/starting_state.json', start)
    if (stage / 'complete.json').is_file():
        _bound_round(arm_root, manifest, arm, index)
        return
    previous = [t for batch in manifest['batches'][:index] for t in batch['learning']]
    current = manifest['batches'][index]
    tasks = previous + [t for phase in ('learning','primary','meta') for t in current[phase]]
    archive = arm_root / 'learning'
    archive.mkdir(exist_ok=True)
    with open_stage(stage, cfg, manifest, tasks, learning_archive=archive, arm=arm) as adapter:
        state = run_batch(stage / 'batch', state=start, panels=current, adapter=adapter,
                          protocol=manifest['protocol'], budget=manifest['budget']['per_round'],
                          learning_history_tasks=previous, seed=_seed(manifest['seed'], manifest['family'], 'batch', index))
    _checked_state(stage)
    if [row['task_id'] for row in state['ledger']] != [t['id'] for t in previous + current['learning']]:
        raise ValueError('Committed learning prefix differs from the registered stream')
    _link_learning(arm_root, stage, state, len(previous))
    save_registration(stage / 'candidate_differences.json', candidate_differences(stage))
    save_registration(stage / 'complete.json', _round_receipt(stage, state))


def _selection_frozen(manifest, state, arm):
    return dict(arm=arm, registration_hash=digest(manifest), state_hash=digest(state), framework=_framework(state),
                panel_hash=digest(manifest['selection']), initial_task_memory='empty', evolve_during_test=False)


def _run_selection(root, cfg, manifest, arm):
    arm_root = root / arm
    state = _bound_round(arm_root, manifest, arm, manifest['rounds'] - 1)
    stage = arm_root / 'selection'
    frozen = _selection_frozen(manifest, state, arm)
    save_registration(stage / 'frozen.json', frozen)
    if (stage / 'complete.json').exists():
        validate_arm_selection(root, manifest, cfg, arm)
        return
    tasks = manifest['selection']
    staged = [manifest['batches'][0]['learning'][0], *tasks]
    with open_stage(stage, cfg, manifest, staged, arm=arm) as adapter:
        results, costs = _native_panel(stage, adapter, [frozen['framework']], tasks, manifest['seed'], arms=[arm])
    result = results[0]
    summary = dict(arm=arm, successes=result['counts']['all']['succeeded'], tasks=len(tasks),
                   panel_hash=digest(tasks), state_hash=frozen['state_hash'], registration_hash=digest(manifest),
                   model_config_hash=digest(cfg), frozen_hash=digest(frozen), result=result, costs=costs)
    save_registration(stage / 'summary.json', summary)
    save_registration(stage / 'complete.json', dict(summary_hash=digest(summary)))
    validate_arm_selection(root, manifest, cfg, arm)


def validate_arm_selection(model_root, manifest, cfg, arm):
    """Rebind the selection result to the sealed scores, rollout job and audited last checkpoint."""
    root = Path(model_root)
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    _check_model_root(root, manifest, cfg)
    state = _bound_round(root / arm, manifest, arm, manifest['rounds'] - 1)
    stage = root / arm / 'selection'
    summary = _read(stage / 'summary.json')
    frozen = _selection_frozen(manifest, state, arm)
    tasks = manifest['selection']
    result = summary['result']
    episodes = result['episodes']
    if (summary['arm'] != arm or result['arm'] != arm or summary['model_config_hash'] != digest(cfg)
            or summary['panel_hash'] != digest(tasks) or summary['state_hash'] != digest(state)
            or summary['registration_hash'] != digest(manifest) or summary['frozen_hash'] != digest(frozen)
            or _read(stage / 'frozen.json') != frozen or _read(stage / 'complete.json') != {'summary_hash': digest(summary)}
            or summary['tasks'] != len(tasks) or [r['task_id'] for r in episodes] != [t['id'] for t in tasks]
            or result['mechanism_hash'] != digest(state['mechanism']) or result['policy_hash'] != digest(state['evolver'])
            or result['counts']['all']['attempted'] != len(tasks) or summary['successes'] != sum(r['score'] for r in episodes)
            or summary['successes'] != result['counts']['all']['succeeded']):
        raise ValueError('Selection score, registered order, or frozen arm identity changed')
    key = result['evaluation_key']
    runtime = _read(stage / 'runtime.json')
    seeds = [_seed(manifest['seed'], 'native', t['id']) for t in tasks]
    if (runtime['arm'] != arm or runtime['panel_hash'] != digest(manifest)
            or key != _native_evaluation_key(digest(runtime), state['mechanism'], tasks, seeds, arm)):
        raise ValueError('Selection evaluation key differs from the frozen mechanism, runtime, seeds or arm')
    job = _read(stage / 'batch/jobs/evaluation' / key / 'result.json')
    native = job['outcome']
    if (not native['ok'] or digest(native) != job['outcome_hash'] or job['request_hash'] != digest(key) or
            [[r[k] for k in ('task_id','episode_hash','status','score','native_score')] for r in native['value']] !=
            [[r[k] for k in ('task_id','episode_hash','status','score','native_score')] for r in episodes]):
        raise ValueError('Selection summary differs from the audited native evaluation')
    return summary


def run_arm_stage(root, cfg, manifest, arm, stage):
    validate_coevolution_manifest(manifest)
    _check_model_root(root, manifest, cfg)
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    rounds = {_round_name(i): i for i in range(manifest['rounds'])}
    with _lock(root / arm):
        if stage == 'selection' and manifest['protocol'] not in V5_SMOKE_PROTOCOLS:
            _run_selection(root, cfg, manifest, arm)
        elif stage in rounds:
            _run_round(root, cfg, manifest, arm, rounds[stage])
        else:
            raise ValueError('Unregistered campaign stage')


def run_arm(root, manifest_path, cfg_path, arm, *, first_round_only=False, evolution_only=False):
    manifest_path, cfg_path = Path(manifest_path).resolve(), Path(cfg_path).resolve()
    root = Path(root).resolve()
    manifest, cfg = _read(manifest_path), _read(cfg_path)
    validate_coevolution_manifest(manifest)
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    with _lock(root):
        save_registration(root / 'registration.json', manifest)
        save_registration(model_configuration_path(root, manifest, cfg), _configuration(cfg))
        smoke = first_round_only or manifest["protocol"] in V5_SMOKE_PROTOCOLS
        stages = [_round_name(i) for i in range(1 if smoke else manifest['rounds'])]
        if not (smoke or evolution_only):
            stages.append('selection')
        for stage in stages:
            print(f'{arm} {stage}', flush=True)
            subprocess.run([sys.executable, '-m', 'rsi_paired', 'coevolve-stage', '--manifest', str(manifest_path),
                            '--model-config', str(cfg_path), '--out', str(root), '--arm', arm, '--stage', stage], check=True)


def all_arms_final_registration(manifest):
    tasks = manifest['final']
    if manifest['protocol'] not in (COEVOLUTION_MIXED_10X60_PROTOCOL, *V5_FORMAL_PROTOCOLS) or len(tasks) != 100:
        raise ValueError('The four-arm final requires the registered mixed 100-task panel')
    return dict(arms=list(ARMS), tasks=len(tasks), panel_hash=digest(tasks), registration_hash=digest(manifest),
                initial_control='shared_once_per_model')


def all_arms_final_plan(root, manifest):
    path = root / 'all-arms-final.json'
    if not path.exists():
        if (root / 'source-all-arms-final.json').exists():
            raise ValueError('Missing required four-arm final registration')
        return None
    plan = _read(path)
    if plan != all_arms_final_registration(manifest):
        raise ValueError('Four-arm final registration differs from the frozen panel')
    return plan


def _all_arms_frozen(root, manifest, winner, plan):
    states = {arm: _bound_round(root / arm, manifest, arm, manifest['rounds'] - 1) for arm in ARMS}
    frameworks = {'initial': _framework(initial_state(arm=winner['arm']))}
    frameworks.update({arm: _framework(state) for arm, state in states.items()})
    return dict(arm=winner['arm'], winner_hash=digest(winner), registration_hash=digest(manifest),
                plan_hash=digest(plan), panel_hash=digest(manifest['final']),
                state_hashes={arm: digest(state) for arm, state in states.items()}, frameworks=frameworks,
                initial_task_memory='separate_empty_banks', evolve_during_test=False)


def _all_arms_summary(frozen, cfg, tasks, results, costs):
    if [r['arm'] for r in results] != ['initial', *ARMS] or len({r['evaluation_key'] for r in results}) != len(results):
        raise ValueError('The control and four arms need distinct native evaluations')
    initial = results[0]
    comparisons = {row['arm']: _final_comparison([initial, dict(row, arm='final')], tasks) for row in results[1:]}
    winner = frozen['arm']
    return dict(arm=winner, winner_hash=frozen['winner_hash'], frozen_hash=digest(frozen),
                plan_hash=frozen['plan_hash'], registration_hash=frozen['registration_hash'],
                model_config_hash=digest(cfg), comparison=comparisons[winner], comparisons=comparisons,
                results=results, costs=costs)


def _final_receipt(summary):
    return dict(final_hash=digest(summary), winner_hash=summary['winner_hash'],
                registration_hash=summary['registration_hash'], arm=summary['arm'])


def validate_all_arms_final(root, cfg, manifest, winner, plan):
    """Verify the sealed four-arm result against separate jobs and last-round checkpoints."""
    stage = root / 'final'
    frozen = _all_arms_frozen(root, manifest, winner, plan)
    summary = _read(stage / 'summary.json')
    tasks = manifest['final']
    if (_read(stage / 'frozen.json') != frozen or _read(root / 'complete.json') != _final_receipt(summary)
            or summary != _all_arms_summary(frozen, cfg, tasks, summary['results'], summary['costs'])):
        raise ValueError('Four-arm final summary does not match its frozen registration')
    runtime = _read(stage / 'runtime.json')
    if runtime['arm'] != winner['arm'] or runtime['panel_hash'] != digest(manifest):
        raise ValueError('Four-arm final runtime differs from the registered model stage')
    seeds = [_seed(manifest['seed'], 'native', task['id']) for task in tasks]
    for result in summary['results']:
        arm = result['arm']
        framework = frozen['frameworks'][arm]
        source = framework['mechanism']
        key = _native_evaluation_key(digest(runtime), source, tasks, seeds, arm)
        if (result['evaluation_key'] != key or result['mechanism_hash'] != digest(source)
                or result['policy_hash'] != digest(framework['evolver'])):
            raise ValueError(f'Wrong frozen configuration for final arm {arm}')
        job = _read(stage / 'batch/jobs/evaluation' / key / 'result.json')
        native = job['outcome']
        fields = ('task_id', 'episode_hash', 'status', 'score', 'native_score')
        if (not native['ok'] or job['outcome_hash'] != digest(native) or job['request_hash'] != digest(key)
                or [[row[k] for k in fields] + [row['evidence']['steps']] for row in native['value']] !=
                [[row[k] for k in fields] + [row['recorded_steps']] for row in result['episodes']]):
            raise ValueError(f'Final evaluation differs from the audited native job for {arm}')
    return summary


def _run_all_arms_final(root, cfg, manifest, winner, plan):
    if (root / 'complete.json').exists():
        validate_all_arms_final(root, cfg, manifest, winner, plan)
        return
    stage = root / 'final'
    frozen = _all_arms_frozen(root, manifest, winner, plan)
    save_registration(stage / 'frozen.json', frozen)
    tasks = manifest['final']
    labels = ('initial', *ARMS)
    with open_stage(stage, cfg, manifest, [manifest['batches'][0]['learning'][0], *tasks], arm=winner['arm']) as adapter:
        results, costs = _native_panel(stage, adapter, [frozen['frameworks'][arm] for arm in labels],
                                       tasks, manifest['seed'], arms=labels)
    summary = _all_arms_summary(frozen, cfg, tasks, results, costs)
    save_registration(stage / 'summary.json', summary)
    save_registration(root / 'complete.json', _final_receipt(summary))
    validate_all_arms_final(root, cfg, manifest, winner, plan)


def run_champion(root, cfg, manifest, winner_path):
    from .coevolution_selection import verify_winner
    root = Path(root).resolve()
    winner_path = Path(winner_path).resolve()
    if winner_path != root.parent / 'winner.json':
        raise ValueError('The champion must be registered by the pooled two-model comparison')
    validate_coevolution_manifest(manifest)
    with _lock(root):
        _check_model_root(root, manifest, cfg)
        arm = verify_winner(winner_path, manifest, root, cfg)
        plan = all_arms_final_plan(root.parent, manifest)
        if plan is not None:
            _run_all_arms_final(root, cfg, manifest, _read(winner_path), plan)
            return
        state = _bound_round(root / arm, manifest, arm, manifest['rounds'] - 1)
        tasks = manifest['final']
        frameworks = {'initial': _framework(initial_state(arm=arm)), 'final': _framework(state)}
        frozen = dict(arm=arm, state_hash=digest(state), winner_hash=digest(_read(winner_path)),
                      registration_hash=digest(manifest), frameworks=frameworks, panel_hash=digest(tasks),
                      initial_task_memory='separate_empty_banks', evolve_during_test=False)
        save_registration(root / 'final/frozen.json', frozen)
        with open_stage(root / 'final', cfg, manifest, [manifest['batches'][0]['learning'][0], *tasks], arm=arm) as adapter:
            results, costs = _native_panel(root / 'final', adapter, list(frameworks.values()), tasks, manifest['seed'],
                                           arms=('initial', 'final'))
        summary = dict(arm=arm, winner_hash=frozen['winner_hash'], frozen_hash=digest(frozen),
                       registration_hash=digest(manifest), model_config_hash=digest(cfg),
                       comparison=_final_comparison(results, tasks), results=results, costs=costs)
        save_registration(root / 'final/summary.json', summary)
        save_registration(root / 'complete.json', dict(final_hash=digest(summary), winner_hash=frozen['winner_hash'],
                                                       registration_hash=digest(manifest), arm=arm))
