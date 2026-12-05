"""Compile the registered v6.2 role schema using the inference engine's grammar version."""
from functools import lru_cache
from importlib.metadata import version
import json
import os
import subprocess
import sys
from threading import Lock


XGRAMMAR_VERSION = '0.2.9'
MAX_WHITESPACE = 8
_lock = Lock()


def _compile(schema, package_version, whitespace):
    if version('xgrammar') != package_version:
        raise RuntimeError(f'Role grammar requires xgrammar {package_version}')
    from xgrammar import Grammar
    return str(Grammar.from_json_schema(schema, max_whitespace_cnt=whitespace))


@lru_cache(maxsize=128)
def _cached(schema, python, package_version, whitespace):
    if python:
        # The experiment and inference service may have separate Python environments.
        # The helper consumes schema data on stdin and never loads model weights.
        proc = subprocess.run([python, '-I', __file__, package_version, str(whitespace)],
                              input=schema, text=True, capture_output=True, timeout=120,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        if proc.returncode or not proc.stdout.strip():
            raise RuntimeError('Role grammar compilation failed: ' + proc.stderr[-1500:])
        return proc.stdout
    return _compile(schema, package_version, whitespace)


def bounded_grammar(schema):
    # XGrammar uses property order for generation. Preserve the supplied order in
    # both the cache identity and compiler input.
    data = json.dumps(schema, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    python = os.environ.get('EVOMEMORY_XGRAMMAR_PYTHON')
    with _lock:
        return _cached(data, python, XGRAMMAR_VERSION, MAX_WHITESPACE)


if __name__ == '__main__':
    sys.stdout.write(_compile(sys.stdin.read(), sys.argv[1], int(sys.argv[2])))
