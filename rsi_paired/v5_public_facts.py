"""Lossless reuse of learning measurements already displayed in a later public packet."""
from .v5_role_facts import VERSION


LEARNING_REFERENCE = ('Copy /development_evidence/records and /development_evidence/family_scores/learning. '
                      'Replace IDs with this scope prefix (first 16 hex digits), plus -r and record index '
                      'or -s and alphabetically sorted family index, starting at zero.')


def expanded_fact_pre(packet):
    """Recover precisely the earlier scoped facts, including their original citation IDs."""
    pre = packet['pre']
    facts = pre.get('development_evidence', {})
    if 'learning_reference' not in facts:
        return pre
    if (set(facts) != {'version', 'phase', 'scope', 'learning_reference'} or facts['version'] != VERSION
            or facts['learning_reference'] != LEARNING_REFERENCE):
        raise ValueError('Invalid shared development learning reference')
    current = packet['development_evidence']
    prefix = facts['scope'][:16]
    scores = {family: dict(row, id=f'{prefix}-s{index}') for index, (family, row)
              in enumerate(sorted(current['family_scores']['learning'].items()))}
    records = [dict(row, id=f'{prefix}-r{index}') for index, row in enumerate(current['records'])]
    return dict(pre, development_evidence=dict(version=VERSION, phase=facts['phase'], scope=facts['scope'],
                                               family_scores={'learning': scores}, records=records))


def share_learning_facts(packet):
    pre = packet['pre']
    earlier = pre.get('development_evidence')
    if not earlier or earlier.get('version') != VERSION:
        return
    reference = {key: earlier[key] for key in ('version', 'scope', 'phase')}
    reference['learning_reference'] = LEARNING_REFERENCE
    compact = dict(pre, development_evidence=reference)
    # A different sample or layout must remain explicitly displayed.
    if expanded_fact_pre(dict(packet, pre=compact)) == pre:
        packet['pre'] = compact
