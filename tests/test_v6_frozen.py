"""Exercise the v6 cold-start entry point using ten synthetic rounds and a synthetic final panel."""
from contextlib import contextmanager
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evomem.common import read, write
from rsi_paired import audit, campaign, runner, v6_native, v6_roles, v6_workflow
from rsi_paired.__main__ import main
from rsi_paired.panel import save_registration
from rsi_paired.v6_panel import build_manifest
from rsi_paired.workflow import _seed, digest
from tests.test_rsi_family_campaign import FixtureWireAudit, PanelAdapter
from tests.test_v6_panel import assets
from tests.test_v6_workflow import NativeFixture, Roles


class FinalRoundProposal(Roles):
    """Only the tenth round deploys a different synthetic source."""

    def generate_groups(self, journal, *, roles_by_branch, evidence, **kwargs):
        if len(evidence['history']) < 9:
            return {name: {} for name in roles_by_branch}
        return super().generate_groups(journal, roles_by_branch=roles_by_branch, evidence=evidence, **kwargs)

    def revise_roles(self, journal, **kwargs):
        return {'pending': None}


class TrainingEvaluator(NativeFixture):
    def evaluate(self, source, memory, tasks, seeds, *, job, stage):
        branch = super().evaluate(source, memory, tasks, seeds, job=job, stage=stage)
        for row, task in zip(branch['rows'], tasks):
            row['family'] = task['family']
        return branch


def test_new_evolution_cannot_append_rounds_or_frozen_scores_to_previous_version(tmp_path, assets):
    zip_path, original = assets
    plan = build_manifest(zip_path, zip_path, original)
    cfg = dict(model_name='synthetic', base_url='http://127.0.0.1:1/v1', tokenizer_path='synthetic',
               checkpoint_manifest=str(tmp_path / 'synthetic-model'))
    previous = dict(arm='D', manifest_hash=digest(plan), model_hash=digest(cfg))
    identity = tmp_path / 'D' / 'identity.json'
    save_registration(identity, previous)
    for entry in (v6_workflow.run_arm, v6_workflow.run_frozen):
        with pytest.raises(ValueError, match='registration'):
            entry(tmp_path, cfg, plan)
    assert read(identity) == previous
    assert not (tmp_path / 'D' / 'round-01').exists()


def test_frozen_binds_tenth_deployment_and_two_independent_empty_banks(tmp_path, monkeypatch, assets):
    zip_path, original = assets
    plan = build_manifest(zip_path, zip_path, original)
    assert plan['scope'] == 'formal' and len(plan['rounds']) == 10
    assert len(plan['final']) == 100 and all('synthetic' in t['group_id'] for t in plan['final'])
    root = tmp_path / 'cold-comparison'
    cfg = dict(model_name='synthetic', base_url='http://127.0.0.1:1/v1', tokenizer_path='synthetic',
               checkpoint_manifest=str(tmp_path / 'synthetic-model'), candidate_workers=4, frozen_workers=1)
    training = TrainingEvaluator()
    final = PanelAdapter()  # Checks incoming memory is empty, then mutates that bank.

    @contextmanager
    def open_synthetic(stage, config, registration, tasks, *, arm, **kwargs):
        assert config == cfg and registration == plan and arm == 'D'
        assert kwargs.get('frozen', False) == (stage.name == 'frozen')
        save_registration(stage / 'runtime.json', {'synthetic': True, 'registration': digest(plan)})
        if stage.name == 'frozen':
            assert tasks == [plan['bootstrap'][0], *plan['final']]
            yield final
        else:
            index = int(stage.name.removeprefix('round-')) - 1
            block = plan['rounds'][index]
            assert tasks == (plan['bootstrap'] if index == 0 else []) + block['screen'] + block['confirm']
            yield SimpleNamespace(native=training, fingerprint='fixture')

    monkeypatch.setattr(runner, 'open_stage', open_synthetic)
    monkeypatch.setattr(v6_native, 'V6Native', lambda native, archive: native)
    monkeypatch.setattr(v6_roles, 'V6Roles', lambda api: FinalRoundProposal())
    monkeypatch.setattr(v6_workflow, 'audit_scoring', lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(audit, 'Audit', FixtureWireAudit)
    monkeypatch.setattr(campaign, 'Audit', FixtureWireAudit)
    state = v6_workflow.run_arm(root, cfg, plan)
    assert state['mechanism'] == 'child'
    assert state['memory']['seen'] == [t['id'] for t in plan['bootstrap']] + [
        t['id'] for batch in plan['rounds'] for t in batch['confirm']]
    ninth = read(root / 'D/round-09/batch/commit.json')['state']
    initial_source = runner.initial_state(arm='D')['mechanism']
    assert ninth['mechanism'] == initial_source
    arm_marker = root / 'D/complete.json'
    complete = read(arm_marker)
    write(arm_marker, dict(complete, rounds=9, state_hash=digest(ninth)))
    with pytest.raises(ValueError, match='registered budget'):
        v6_workflow.run_frozen(root, cfg, plan)
    assert not final.calls
    write(arm_marker, complete)

    summary = v6_workflow.run_frozen(root, cfg, plan)
    assert [call[1] for call in final.calls] == [initial_source, state['mechanism']]
    assert final.calls[0][0] != final.calls[1][0]
    assert all(tasks == plan['final'] and seeds == [_seed(plan['seed'], 'native', t['id']) for t in tasks]
               for _, _, tasks, seeds in final.calls)
    assert [r['arm'] for r in summary['results']] == ['initial', 'final']
    assert summary['comparison']['paired_native']['ties'] == 100
    frozen = root / 'D/frozen'
    assert read(frozen / 'frozen.json') == dict(**complete, panel_hash=digest(plan['final']),
                                                 initial_memory='empty', final_memory='empty')
    assert read(frozen / 'complete.json') == {'summary_hash': digest(summary)}
    config_path = tmp_path / 'synthetic-config.json'
    write(config_path, cfg)
    with patch.dict(os.environ):
        main(['v6-frozen', '--manifest', str(root / 'registration.json'),
              '--model-config', str(config_path), '--out', str(root), '--arm', 'D'])
    assert read(frozen / 'summary.json') == summary
    assert len(final.calls) == 2


def test_engineering_checkpoint_cannot_open_registered_holdout(tmp_path, monkeypatch, assets):
    zip_path, original = assets
    small = build_manifest(zip_path, zip_path, original, rounds=2, bootstrap_per_family=1,
                           screen_per_family=1, confirm_per_family=1)
    assert small['scope'] == 'engineering' and small['final'] == original['final']
    monkeypatch.setattr(runner, 'open_stage', lambda *a, **kw: pytest.fail('engineering opened the final panel'))
    with pytest.raises(ValueError, match='[Ff]ormal'):
        v6_workflow.run_frozen(tmp_path / 'engineering', {'model_name': 'synthetic'}, small)
