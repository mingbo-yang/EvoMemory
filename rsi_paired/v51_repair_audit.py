"""Audit the journal and physical sends of v5.1 resource corrections at round close."""
from collections import defaultdict

from .workflow import digest


def verify_repair_inventory(audit, status):
    expected = audit.storage_jobs
    roots = ('storage_repairs', 'storage_checks')
    actual = set()
    for kind in roots:
        base = audit.batch / 'jobs' / kind
        if not base.exists():
            continue
        for path in base.rglob('*'):
            if path.is_file() and (path.name == 'result.json' or path.name.startswith('attempt-')):
                actual.add(path.parent.relative_to(audit.batch / 'jobs').as_posix())
        # Also detect unregistered empty branches. Parent directories of registered jobs are legitimate.
        if status != 'meta_incomplete':
            allowed = {prefix for job in expected for prefix in _prefixes(job)}
            for path in base.rglob('*'):
                if path.is_dir() and 'private' not in path.relative_to(base).parts:
                    audit.check(path.relative_to(audit.batch/'jobs').as_posix() in allowed,
                                'Unexpected directory in resource correction journal')
    if status == 'meta_incomplete':
        audit.check(expected <= actual, 'Missing sealed resource correction or check')
    else:
        audit.check(expected == actual, 'Unregistered or omitted resource correction request or check')

    if not audit.real:
        return
    costs_by_key = defaultdict(list)
    from .audit import lines, read, totals
    costs_file = audit.root / 'roles/role_costs.jsonl'
    if costs_file.exists():
        for row in lines(costs_file):
            costs_by_key[row.get('request_key')].append(row)
    intended = paid = missing = 0
    branch_costs = {branch: {kind: [] for kind in ('generation', 'storage_repair')} for branch in ('P', 'O', 'N')}
    branch_intents = defaultdict(int)
    for key, sends in audit.intents.items():
        candidate = _candidate_job(sends[0].get('job')) if audit.branch_storage_repair else None
        if candidate is not None:
            branch, kind = candidate
            for send in sends:
                binding = {k: send.get(k) for k in ('role', 'job', 'model_fingerprint', 'policy_hash', 'request')}
                audit.check(digest(binding) == key and send.get('job') == sends[0].get('job'),
                            'Invalid candidate cost attribution')
            billed = costs_by_key[key]
            audit.check(len(billed) <= len(sends) and all(row.get('role') == sends[0]['role'] for row in billed),
                        'Candidate cost differs from the recorded send')
            branch_intents[branch, kind] += len(sends)
            branch_costs[branch][kind].extend(billed)
        relevant = [s for s in sends if (s.get('job') or '').startswith('batch/jobs/storage_repairs/')]
        if not relevant:
            continue
        job = relevant[0]['job']
        logical = job.removeprefix('batch/jobs/').removesuffix('/private')
        audit.check(logical in actual and job.endswith('/private'), 'Unregistered physical storage correction send')
        first = relevant[0]
        for send in sends:
            binding = {k: send.get(k) for k in ('role', 'job', 'model_fingerprint', 'policy_hash', 'request')}
            audit.check(digest(binding) == key and send.get('job') == job and send.get('role') == 'propose'
                        and send.get('public_hash') == first.get('public_hash'),
                        'Storage correction retry changed its payload or job')
        billed = costs_by_key[key]
        intended += len(sends)
        paid += len(billed)
        missing += len(sends) - len(billed)
        # A process killed between persisting its intent and its provider receipt can leave
        # an unknown-cost intent. Journal recovery retains it alongside the eventual response.
        audit.check(len(billed) <= len(sends) and all(r.get('role') == 'propose' for r in billed),
                    'Storage correction billed more sends than its intents or used a different role')
        received = [r for r in billed if r.get('status') == 'received']
        audit.check(len(received) <= 1, 'Storage correction billed multiple completed responses for one logical job')
        if received:
            response_path = audit.root / 'roles/requests' / key / 'response.json'
            if audit.check(response_path.is_file(), 'Paid storage correction lacks its actual response'):
                usage = read(response_path).get('usage') or {}
                audit.check(all(received[0].get(k) == usage.get(k) for k in ('prompt_tokens', 'completion_tokens')),
                            'Storage correction token cost differs from response')
    audit.report['costs']['storage_corrections'] = dict(intents=intended, cost_rows=paid, missing_cost_rows=missing)
    if audit.branch_storage_repair:
        audit.report['costs']['candidate_branches'] = {
            branch: {kind: dict(totals(rows), intents=branch_intents[branch, kind])
                     for kind, rows in by_kind.items()}
            for branch, by_kind in branch_costs.items()
        }


def _candidate_job(job):
    parts = (job or '').split('/')
    if len(parts) < 5 or parts[:2] != ['batch', 'jobs'] or parts[-1] != 'private':
        return None
    group, slot = parts[2:4]
    if group == 'storage_repairs':
        branch = slot.partition('-')[0] if '-' in slot else 'P'
        return (branch, 'storage_repair') if branch in ('P', 'O', 'N') else None
    if group in ('plans', 'proposals') and slot[:1] in ('P', 'O', 'N'):
        return slot[0], 'generation'
    return None


def _prefixes(job):
    parts = job.split('/')
    return ('/'.join(parts[:n]) for n in range(1, len(parts) + 1))
