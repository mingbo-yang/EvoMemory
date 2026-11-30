"""Host-owned parser for the v5.1 source declaration of family storage capacity."""
from functools import lru_cache
import io
import json
import tokenize

from .policy import Rejected
from .protocol import CAPACITY_TOKENS

MIN_CAPACITY_TOKENS = 4096
MAX_CAPACITY_TOKENS = 32768
FAMILIES = frozenset(('clean', 'cool', 'heat', 'light', 'simple', 'two'))
STORAGE_VERSION = 'family-capacity-v1'
PREFIX = '# memory_capacity_tokens:'


def _distinct_pairs(pairs):
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError('duplicate family')
    return mapping


@lru_cache(maxsize=128)
def _parse(source):
    """Only real comment tokens may declare a capacity, never text in a quoted string."""
    if 'memory_capacity_tokens' not in source:
        return ()
    found = None
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT or not token.string[1:].lstrip().startswith('memory_capacity_tokens'):
            continue
        if token.start[1] != 0 or not token.string.startswith(PREFIX) or found is not None:
            raise Rejected('Use a single column-zero # memory_capacity_tokens: JSON object declaration')
        try:
            found = json.loads(token.string[len(PREFIX):], object_pairs_hook=_distinct_pairs)
        except (ValueError, RecursionError) as exc:
            raise Rejected('Invalid memory_capacity_tokens JSON object: ' + str(exc)) from exc
        if (type(found) is not dict or not set(found) <= FAMILIES
                or any(type(v) is not int or not MIN_CAPACITY_TOKENS <= v <= MAX_CAPACITY_TOKENS
                       for v in found.values())):
            raise Rejected('memory_capacity_tokens requires ALFWorld family keys and integer values '
                           f'in [{MIN_CAPACITY_TOKENS}, {MAX_CAPACITY_TOKENS}]')
    return tuple(found.items()) if found else ()


def requested_capacities(source):
    return dict(_parse(source))


def family_capacity(source, family):
    if family not in FAMILIES:
        raise Rejected('Variable storage requires a registered ALFWorld task family')
    return requested_capacities(source).get(family, CAPACITY_TOKENS)


def storage_budget(capacity, used):
    return dict(capacity_tokens=capacity, used_tokens=used, remaining_tokens=capacity - used)
