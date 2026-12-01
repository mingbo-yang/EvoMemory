"""A versioned method uses the same formal games and a disjoint engineering panel."""
from copy import deepcopy
import pytest

from rsi_paired import mixed_panel, v5_panel
from rsi_paired.coevolution_panel import validate_coevolution_manifest
from rsi_paired.panel import MIXED_FAMILIES, V5_FORMAL, V5_SMOKE
from tests.test_mixed_panel import synthetic_mixed_manifest


def test_v5_formal_binding_and_engineering_exclusion(tmp_path, monkeypatch):
    source = synthetic_mixed_manifest(tmp_path, monkeypatch)
    formal = v5_panel.register_v5(source)
    assert formal['protocol'] == V5_FORMAL
    assert all(formal[k] == source[k] for k in ('batches', 'selection', 'final', 'seed'))
    validate_coevolution_manifest(formal)
    forged = deepcopy(formal)
    forged['original_registration_hash'] = '0' * 64
    with pytest.raises(ValueError, match='original registration'):
        validate_coevolution_manifest(forged)

    for name in ('_catalogue', '_task', 'file_hash'):
        monkeypatch.setattr(v5_panel, name, getattr(mixed_panel, name))
    asset = tmp_path / 'mixed-synthetic.zip'
    short = v5_panel.register_v5(source, games=asset, metadata=asset)
    validate_coevolution_manifest(short)
    assert short['protocol'] == V5_SMOKE and short['rounds'] == 1
    original = [t for batch in source['batches'] for tasks in batch.values() for t in tasks]
    original += source['selection'] + source['final']
    seen = {t['game_sha256'] for t in original}
    for rows in short['batches'][0].values():
        assert sorted(t['family'] for t in rows) == list(MIXED_FAMILIES)
        assert all(t['split'] == 'train' and t['game_sha256'] not in seen for t in rows)


def test_storage_evolution_is_registered_separately(tmp_path, monkeypatch):
    from rsi_paired.panel import V51_FORMAL, V51_SMOKE, coevolution_shape

    original = synthetic_mixed_manifest(tmp_path, monkeypatch)
    formal = v5_panel.register_v5(original, storage_evolution=True)
    validate_coevolution_manifest(formal)
    assert formal['storage_evolution']['shared_format_syntax_storage_repairs_per_candidate'] == 5
    assert formal['protocol'] == V51_FORMAL
    assert coevolution_shape(V51_FORMAL) == (10, 60)
    assert formal['original_registration_hash'] == v5_panel.register_v5(original)['original_registration_hash']
    assert all(formal[k] == original[k] for k in ('selection', 'final', 'batches', 'seed'))
    altered = deepcopy(formal)
    altered['storage_evolution']['max_tokens'] += 1
    with pytest.raises(ValueError, match='storage or repair limits'):
        validate_coevolution_manifest(altered)

    for name in ('_catalogue', '_task', 'file_hash'):
        monkeypatch.setattr(v5_panel, name, getattr(mixed_panel, name))
    asset = tmp_path / 'mixed-synthetic.zip'
    smoke = v5_panel.register_v5(original, games=asset, metadata=asset, storage_evolution=True)
    validate_coevolution_manifest(smoke)
    assert smoke['protocol'] == V51_SMOKE
    assert coevolution_shape(V51_SMOKE) == (1, 6)
    smoke['final'] = original['selection'][:1]
    validate_coevolution_manifest(smoke)
    smoke['final'] *= 2
    with pytest.raises(ValueError, match='Repeated engineering game'):
        validate_coevolution_manifest(smoke)
