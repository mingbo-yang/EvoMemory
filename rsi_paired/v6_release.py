"""Content identity shared by all models running the v6.2 experiment."""
import os
from pathlib import Path

from evomem.common import digest, file_hash


def source_digest():
    root = Path(__file__).resolve().parents[1]
    packages = ('benchmarks', 'evomem', 'math_apps_online', 'phase1_codegen', 'rsi_paired', 'scripts')
    files = [p for package in packages for p in (root / package).rglob('*')
             if p.is_file() and p.suffix in ('.py', '.json') and '__pycache__' not in p.parts]
    current = digest({p.relative_to(root).as_posix(): file_hash(p) for p in files})
    expected = os.environ.get('EVOMEMORY_EXPECT_SOURCE_SHA256')
    if expected is not None and current != expected:
        raise ValueError('Runtime source differs from the registered release')
    return current
