"""Exercise direct frozen evaluation with synthetic sealed checkpoints and native rows."""
from contextlib import contextmanager
from pathlib import Path

import pytest

from rsi_paired import campaign, coevolution_campaign as c, coevolution_frozen as f
from rsi_paired.__main__ import main
from rsi_paired.panel import COEVOLUTION_6X30_PROTOCOL, save_registration
from rsi_paired.workflow import _read, _write, digest
from tests.test_coevolution_panel import panel
from tests.test_rsi_family_campaign import FixtureWireAudit, PanelAdapter


def test_frozen_uses_last_checkpoint_without_selection_and_reuses_control(tmp_path, monkeypatch):
    manifest = panel(monkeypatch, tmp_path, 610, protocol=COEVOLUTION_6X30_PROTOCOL)
    root = tmp_path / 'local-model-label'
    cfg = {'model_name': 'custom-test-model'}
    save_registration(root / 'registration.json', manifest)
    save_registration(root / 'configuration.json', c._configuration(cfg))
    last = manifest['rounds'] - 1
    for arm in ('A', 'D'):
        stage = root / arm / c._round_name(last)
        state = c.initial_state(arm=arm)
        state.update(mechanism=f'last-checkpoint-{arm}', history=[{}] * manifest['rounds'],
                     ledger=[{'task_id': t['id']} for b in manifest['batches'] for t in b['learning']])
        batch = manifest['batches'][last]
        save_registration(stage / 'batch/registration.json',
                          dict(protocol=manifest['protocol'], budget=manifest['budget']['per_round'],
                               panels=batch, panel_hash=digest(batch)))
        save_registration(stage / 'batch/commit.json', dict(state=state, state_hash=digest(state)))
        save_registration(stage / 'batch/resolved_panels.json', batch)
        save_registration(stage / 'candidate_differences.json', {})
        save_registration(stage / 'complete.json', c._round_receipt(stage, state))

    calls = []

    @contextmanager
    def open_synthetic(stage, config, registered, tasks, *, arm):
        assert tasks[1:] == manifest['final']
        checkpoint = 'synthetic-checkpoint'
        runtime = dict(arm=arm, checkpoint_hash=checkpoint, panel_hash=digest(registered),
                       model_config_hash=digest(dict(config, model_fingerprint=checkpoint, seed=manifest['seed'])))
        save_registration(stage / 'runtime.json', runtime)
        adapter = PanelAdapter()
        adapter.fingerprint = digest(runtime)
        adapter.calls = calls
        yield adapter

    monkeypatch.setattr(f, 'open_stage', open_synthetic)
    monkeypatch.setattr(campaign, 'Audit', FixtureWireAudit)
    first = f.run_frozen(root, cfg, manifest, ['D'])
    both = f.run_frozen(root, cfg, manifest, ['A', 'D'])
    assert first['D'] == both['D']
    assert [call[1] for call in calls] == [c.initial_state()['mechanism'], 'last-checkpoint-D', 'last-checkpoint-A']
    assert all(call[2:] == calls[0][2:] for call in calls)
    assert both['D']['control_summary_hash'] == both['A']['control_summary_hash']
    assert both['D']['comparison']['paired_native']['ties'] == len(manifest['final'])
    assert not (root.parent / 'winner.json').exists()
    assert not list(root.glob('*/selection'))

    summary_path = root / 'frozen-final/D/summary.json'
    summary = _read(summary_path)
    summary['result']['counts']['all']['succeeded'] = 0
    _write(summary_path, summary)
    _write(summary_path.with_name('complete.json'), {'summary_hash': digest(summary)})
    with pytest.raises(ValueError, match='differs from the sealed evaluation'):
        f.run_frozen(root, cfg, manifest, ['D'])


def test_frozen_cli_dispatches_models_with_separate_configurations(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr('subprocess.run', lambda argv, *, check: calls.append(argv))
    models = [(tmp_path / f'config-{i}', tmp_path / f'model-{i}') for i in range(3)]
    manifest = tmp_path / 'panel'
    args = ['coevolve-frozen', '--manifest', str(manifest), '--arms', 'D', 'B']
    for cfg, root in models:
        args.extend(['--model', str(cfg), str(root)])
    main(args)
    assert [tuple(Path(value) for value in command[7:9]) for command in calls] == models
    assert all(command[-3:] == ['--arms', 'D', 'B'] for command in calls)


def test_evolution_only_does_not_dispatch_selection(tmp_path, monkeypatch):
    manifest = panel(monkeypatch, tmp_path, 610, protocol=COEVOLUTION_6X30_PROTOCOL)
    mp, cfg = tmp_path / 'panel.json', tmp_path / 'model.json'
    save_registration(mp, manifest)
    save_registration(cfg, {'model_name': 'test'})
    calls = []
    monkeypatch.setattr(c.subprocess, 'run', lambda argv, *, check: calls.append(argv))
    monkeypatch.setattr(c, '_configuration', lambda config: {'model_config_hash': digest(config)})
    c.run_arm(tmp_path / 'run', mp, cfg, 'D', evolution_only=True)
    assert [argv[-1] for argv in calls] == [c._round_name(i) for i in range(manifest['rounds'])]
