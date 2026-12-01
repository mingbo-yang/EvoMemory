"""Evaluate designated arms on the registered held-out panel."""
from pathlib import Path

from .campaign import _native_evaluation_key, _native_panel, _native_result
from .coevolution_campaign import ARMS, _bound_round, _check_model_root, _framework
from .coevolution_panel import validate_coevolution_manifest
from .family_campaign import _final_comparison
from .panel import save_registration
from .runner import initial_state, open_stage
from .workflow import _lock, _read, _seed, _validate_score, digest


def _summary(stage, frozen, cfg, manifest, control, costs):
    """Rebuild the reported outcomes from the job sealed by the native evaluator."""
    arm = frozen['arm']
    runtime = _read(stage / 'runtime.json')
    bound_cfg = dict(cfg, model_fingerprint=runtime['checkpoint_hash'], seed=manifest['seed'])
    if (runtime['arm'] != frozen['runtime_arm'] or runtime['panel_hash'] != frozen['registration_hash']
            or runtime['model_config_hash'] != digest(bound_cfg)):
        raise ValueError('Frozen runtime differs from the registered model or panel')
    tasks = manifest['final']
    framework = frozen['framework']
    seeds = [_seed(manifest['seed'], 'native', task['id']) for task in tasks]
    key = _native_evaluation_key(digest(runtime), framework['mechanism'], tasks, seeds, arm)
    job = _read(stage / 'batch/jobs/evaluation' / key / 'result.json')
    native = job['outcome']
    if not native['ok'] or job['request_hash'] != digest(key) or job['outcome_hash'] != digest(native):
        raise ValueError('Frozen native evaluation differs from its sealed job')
    rows = native['value']
    for task, row in zip(tasks, rows, strict=True):
        _validate_score(row, task, classified=True)
    result = _native_result(framework, key, tasks, rows, 0, arm)
    summary = dict(arm=arm, frozen_hash=digest(frozen), registration_hash=frozen['registration_hash'],
                   model_config_hash=frozen['model_config_hash'], panel_hash=frozen['panel_hash'],
                   result=result, costs=costs)
    if control is not None:
        summary['control_summary_hash'] = digest(control)
        summary['comparison'] = _final_comparison([control['result'], dict(result, arm='final')], tasks)
    return summary


def _run_panel(root, cfg, manifest, arm, state, control=None):
    stage = root / 'frozen-final' / arm
    framework = _framework(state)
    runtime_arm = 'A' if arm == 'initial' else arm
    frozen = dict(arm=arm, runtime_arm=runtime_arm, rounds=len(state['history']), state_hash=digest(state),
                  framework=framework, model_config_hash=digest(cfg), registration_hash=digest(manifest),
                  panel_hash=digest(manifest['final']), initial_task_memory='empty', evolve_during_test=False,
                  control_summary_hash=digest(control) if control is not None else None)
    if (stage / 'complete.json').is_file():
        summary = _read(stage / 'summary.json')
        if (_read(stage / 'frozen.json') != frozen
                or _read(stage / 'complete.json') != dict(summary_hash=digest(summary))
                or summary != _summary(stage, frozen, cfg, manifest, control, summary['costs'])):
            raise ValueError(f'Frozen summary differs from the sealed evaluation for {arm}')
        return summary
    save_registration(stage / 'frozen.json', frozen)
    tasks = manifest['final']
    with open_stage(stage, cfg, manifest, [manifest['batches'][0]['learning'][0], *tasks], arm=runtime_arm) as adapter:
        results, costs = _native_panel(stage, adapter, [framework], tasks, manifest['seed'], arms=(arm,))
    summary = _summary(stage, frozen, cfg, manifest, control, costs)
    if results != [summary['result']]:
        raise ValueError(f'Frozen native result changed while sealing {arm}')
    save_registration(stage / 'summary.json', summary)
    save_registration(stage / 'complete.json', dict(summary_hash=digest(summary)))
    return summary


def run_frozen(root, cfg, manifest, arms):
    """Freeze the last deployed checkpoint for each requested method on one model."""
    root = Path(root).resolve()
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or not all(arm in ARMS for arm in arms):
        raise ValueError('Select distinct registered arms for the frozen panel')
    validate_coevolution_manifest(manifest)
    if not manifest.get('final'):
        raise ValueError('The registration has no final panel')
    with _lock(root):
        _check_model_root(root, manifest, cfg)
        states = {arm: _bound_round(root / arm, manifest, arm, manifest['rounds'] - 1) for arm in arms}
        control = _run_panel(root, cfg, manifest, 'initial', initial_state(arm='A'))
        results = {}
        for arm, state in states.items():
            results[arm] = _run_panel(root, cfg, manifest, arm, state, control)
            print(f'{arm} frozen final: {root / "frozen-final" / arm / "summary.json"}', flush=True)
    return results
