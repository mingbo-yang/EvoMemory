"""Scoped, host-measured development facts for the diagnostic and proposing roles."""
import ast
import re

from phase1_codegen.policy import SAFE_CALLS, SAFE_METHODS, EXCEPTION_NAMES
from phase1_codegen.protocol import FEEDBACK_CONTRACT_ID
from .workflow import ContractError, digest
from .v5_self_role import ROLE_OUTPUT_CONTRACT, apply_revision_edit, revision_edit_schema

VERSION = 'development-facts-v1'
FACT_GUIDE = (
    "development_evidence is the host's scoped measurement table. family_scores[panel][family] gives "
    "id, successes and tasks; records lists sampled native episodes with id, family, task_id and score. "
    "Missing panels or families mean unavailable, never zero. Cite current facts by copying id, family "
    "and value ('successes/tasks' or 'success'/'failure') into checked_facts. Explanations and proposed "
    "causes are untested interpretations; a failure label by itself identifies no cause. Use the "
    "underlying displayed transitions to support or refute an interpretation."
)
SCOPED_VERSION = 'development-facts-v6.2'
SCOPED_GUIDE = (
    'Select up to three current fact ID strings in checked_facts. The host supplies their values. '
    'family_scores count full panels, records are individual examples, comparisons are paired host '
    'measurements. A missing measurement is unavailable. Interpret causes as hypotheses and identify '
    'a behavior that could disprove them.'
)
CHECK_LIMIT = 3


def guide(facts):
    return SCOPED_GUIDE if facts.get('version') == SCOPED_VERSION else FACT_GUIDE


def build_facts(phase, binding, panels, learning, *, inquiry_cases=()):
    """All panel counts; one actual success and failure per family from the supplied learning window."""
    scores, samples = {}, {}
    for label, counts in sorted(panels.items()):
        if counts is None:  # An unscored candidate has no denominator.
            continue
        scores[label] = {}
        for family, row in sorted(counts.items()):
            n, k = row['tasks'], row['successes']
            if type(n) is not int or type(k) is not int or not 0 <= k <= n:
                raise ValueError('Invalid measured family score')
            scores[label][family] = dict(successes=k, tasks=n)
    for row in learning:
        if row['status'] == 'completed':
            if row['score'] not in (0, 1) or not row['episode_hash']:
                raise ValueError('Expected a scored native development record')
            family, score = row['family'], int(row['score'])
            samples[family, score] = dict(family=family, task_id=row['task_id'], score=score,
                                          episode_hash=row['episode_hash'])
    records = [samples[key] for key in sorted(samples)]
    # The v6 host selects these cases directly from verified completed ledger
    # rows. A goal-matched success need not be the latest family success sampled above.
    by_episode = {row['episode_hash']: row for row in records}
    for case in inquiry_cases:
        record = {k: case[k] for k in ('family', 'task_id', 'episode_hash', 'score')}
        if record['score'] not in (0, 1) or not record['episode_hash']:
            raise ValueError('Inquiry facts require a scored development episode')
        record['score'] = int(record['score'])
        existing = by_episode.setdefault(record['episode_hash'], record)
        if existing != record:
            raise ValueError('One development episode has inconsistent measured facts')
        if existing is record:
            records.append(record)
    scope = digest([VERSION, phase, binding, scores, records])
    prefix = scope[:16]
    for index, row in enumerate(r for group in scores.values() for r in group.values()):
        row['id'] = f'{prefix}-s{index}'
    for index, row in enumerate(records):
        row['id'] = f'{prefix}-r{index}'
    return dict(version=VERSION, phase=phase, scope=scope, family_scores=scores, records=records)


def scoped_facts(phase, binding, panels, rows, *, comparisons=None, inquiry_cases=(), provenance=None):
    """One signed source for decisions, uniformly presented to old and pending roles."""
    comparisons = comparisons or {}
    provenance = provenance or {}
    facts = build_facts(phase, [SCOPED_VERSION, binding, provenance, comparisons], panels, rows,
                        inquiry_cases=inquiry_cases)
    facts.update(version=SCOPED_VERSION, provenance=provenance, comparisons={})
    prefix = facts['scope'][:16]
    for i, (label, pair) in enumerate(sorted(comparisons.items())):
        parent = pair['parent_successes']
        child = pair['successes']
        n = pair['tasks']
        if not (0 <= parent <= n and 0 <= child <= n and child-parent == pair['wins']-pair['losses']):
            raise ValueError('Inconsistent host paired comparison')
        facts['comparisons'][label] = dict(pair, id=f'{prefix}-p{i}', delta=child-parent,
                direction='win' if child > parent else 'loss' if child < parent else 'tie')
    return facts


def quotes(facts):
    result = {}
    for group in facts['family_scores'].values():
        for family, row in group.items():
            result[row['id']] = dict(id=row['id'], family=family, value=f"{row['successes']}/{row['tasks']}")
    for row in facts['records']:
        result[row['id']] = dict(id=row['id'], family=row['family'], value='success' if row['score'] else 'failure')
    for label, row in facts.get('comparisons', {}).items():
        result[row['id']] = dict(id=row['id'], family=row['family'],
             value=f"{label}: parent {row['parent_successes']}/{row['tasks']}, candidate {row['successes']}/{row['tasks']}, {row['direction']} ({row['delta']:+d})")
    return result


def checked_measurements(items, facts):
    check_facts(items, facts)
    rows = quotes(facts)
    return [rows[item if isinstance(item, str) else item['id']] for item in items]


def check_facts(items, facts):
    available = quotes(facts)
    if not isinstance(items, list) or not int(bool(available)) <= len(items) <= CHECK_LIMIT:
        raise ContractError('Return up to three scoped fact readings; cite a measurement when one is available')
    seen = set()
    for row in items:
        key = row.get('id') if isinstance(row, dict) else row
        is_id = facts['version'] == SCOPED_VERSION and isinstance(row, str)
        if not isinstance(key, str) or key not in available or key in seen or (not is_id and row != available[key]):
            raise ContractError('Incorrect or stale development fact: copy the measured family, value and current ID')
        seen.add(key)


def checks_schema(facts):
    available = quotes(facts)
    if facts['version'] == SCOPED_VERSION:
        item = dict(type='string', enum=sorted(available)) if available else dict(type='string')
        return dict(type='array', minItems=int(bool(available)), maxItems=min(CHECK_LIMIT, len(available)), items=item)
    string = {'type': 'string'}
    fields = {key: dict(type='string', enum=sorted({row[key] for row in available.values()})) if available else string
              for key in ('id', 'family', 'value')}
    return dict(type='array', minItems=int(bool(available)), maxItems=min(CHECK_LIMIT, len(available)),
                items=dict(type='object', properties=fields, required=list(fields), additionalProperties=False))


def _inquiry_case(citation):
    return citation.startswith('inquiry.') and citation.endswith(('.success', '.failure'))


def cited_fact_ids(cite, evidence, facts):
    """Fact readings eligible for this displayed citation, under the existing v5 gate."""
    if cite.startswith('learning.'):
        family = cite.removeprefix('learning.')
        if facts['version'] == SCOPED_VERSION:
            tasks = set(evidence.get(cite, {}).get('tasks', []))
            witness_ids = [row['id'] for row in facts['records'] if row['family'] == family
                           and row['task_id'].removeprefix('rsi-alfworld/') in tasks]
            full = evidence.get(cite, {}).get('full_learning')
            return witness_ids + ([full['id']] if full else [])
        return [k for k, row in quotes(facts).items() if row['family'] == family]
    if _inquiry_case(cite):
        episode = evidence.get(cite, {}).get('episode_hash')
        return [row['id'] for row in facts['records'] if row['episode_hash'] == episode]
    if facts['version'] == SCOPED_VERSION and cite == 'previous.round_feedback':
        return ([row['id'] for key, group in facts['family_scores'].items() if key.startswith(('screen.', 'confirm.'))
                 for row in group.values()] + [r['id'] for r in facts['comparisons'].values()])
    if facts['version'] == SCOPED_VERSION and cite in ('deployed.outcomes', 'mixed.family_outcomes'):
        label = 'published' if cite == 'deployed.outcomes' else 'learning'
        return [row['id'] for row in facts['family_scores'].get(label, {}).values()]
    return [row['id'] for row in facts['family_scores'].get(cite, {}).values()]


def diagnosis_facts(phase, evidence, panels, rows, *, bind_inquiry):
    cases = {key: case for key, case in evidence.items() if _inquiry_case(key)} if bind_inquiry else {}
    facts = build_facts(phase, digest(evidence), panels, rows, inquiry_cases=cases.values())
    return bind_cases(evidence, facts, cases)


def bind_cases(evidence, facts, cases):
    annotated = dict(evidence, development_evidence=facts)
    for ref, case in cases.items():
        ids = cited_fact_ids(ref, evidence, facts)
        if len(ids) != 1:
            raise ValueError('A displayed inquiry case must bind exactly one verified episode reading')
        annotated[ref] = dict(case, record_fact_ids=ids)
    return annotated


def finding_references(evidence):
    """Bind each wire ID to a single displayed origin and its measured fact."""
    facts = evidence['development_evidence']
    origins = {}
    # Prefer an exact individual inquiry when it and the learning sample describe the same record.
    citations = sorted(evidence, key=lambda ref: (not _inquiry_case(ref), not ref.startswith('learning.'), ref))
    for ref in citations:
        fact_ids = cited_fact_ids(ref, evidence, facts)
        if not fact_ids:
            if ref != 'development_evidence':
                origins[ref] = (ref, None)
        else:
            for key in fact_ids:
                origins.setdefault(key, (ref, key))
    for key in quotes(facts):
        origins.setdefault(key, ('development_evidence', key))
    return origins


def expand_finding(finding, evidence):
    if evidence['development_evidence']['version'] != SCOPED_VERSION:
        return finding
    origins = finding_references(evidence)
    refs = finding.get('evidence_ids')
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 2
            or any(not isinstance(key, str) or key not in origins for key in refs)):
        raise ContractError('Finding must select one or two current scoped evidence IDs')
    return dict(finding, evidence_ids=list(dict.fromkeys(origins[key][0] for key in refs)),
                fact_ids=list(dict.fromkeys(origins[key][1] for key in refs if origins[key][1])))


def check_finding(finding, evidence):
    facts = evidence['development_evidence']
    available = quotes(facts)
    ids = finding.get('fact_ids')
    if not isinstance(ids, list) or len(ids) > 2 or any(not isinstance(i, str) or i not in available for i in ids):
        raise ContractError('Diagnostic finding references an unknown development fact')
    if not isinstance(finding.get('evidence_ids'), list):
        raise ContractError('Invalid diagnostic evidence citations')
    eligible = {}
    for cite in finding['evidence_ids']:
        if not isinstance(cite, str):
            raise ContractError('Invalid diagnostic evidence citation')
        eligible[cite] = cited_fact_ids(cite, evidence, facts)
    if finding.get('judgment') == 'supported_defect' and set(eligible) == {FEEDBACK_CONTRACT_ID}:
        raise ContractError('The environment feedback contract alone cannot establish a mechanism defect. '
                            'Also cite the current source or a development observation showing the conflict.')
    relevant = {key for values in eligible.values() for key in values}
    if relevant and not relevant.intersection(ids):
        raise ContractError('Diagnostic finding needs a measured fact matching its cited family or development record',
                            draft=dict(citation_mismatch=dict(provided_fact_ids=ids, verified_fact_ids_by_evidence=eligible)))


_WITNESS_REF = re.compile(r"\b(?:learning|primary|meta)\.[\w]+/\d+/\d+\b")


def check_witnesses(findings, facts, witnesses):
    samples = {row['id']: row['episode_hash'] for row in facts['records']}
    for finding in findings:
        text = finding.get('interpretation', finding.get('observation', ''))
        named = set(_WITNESS_REF.findall(text))
        if not named <= witnesses.keys():
            raise ContractError('Diagnostic explanation names an undisplayed development witness')
        if named:
            hashes = {witnesses[key]['episode_hash'] for key in named}
            for ref in finding.get('fact_ids', []):
                if ref in samples and samples[ref] not in hashes:
                    raise ContractError('Cited episode fact belongs to a different development witness')


def schema_for(role, user, schema):
    """Tight bounds at decoding and admission, including per-claim reviewer explanations."""
    facts = user.get('public_evidence', user.get('evidence', {})).get('development_evidence')
    if facts is None or role not in ('diagnose', 'reviewer_decide', 'decide', 'revise', 'reviewer_revise'):
        return schema
    if role in ('revise', 'reviewer_revise') and user.get('role_output_contract') == ROLE_OUTPUT_CONTRACT:
        return revision_edit_schema(role, checks_schema(facts))
    props = schema['properties']
    props['checked_facts'] = checks_schema(facts)
    schema['required'] = list(props)

    def bound(fields, limit):
        for key in fields:
            if key in props:
                props[key].update(minLength=1, maxLength=limit)

    if role == 'diagnose':
        findings = props['findings']
        findings['maxItems'] = 4
        finding = findings['items']['properties']
        finding['interpretation'] = dict(finding.pop('observation'), minLength=1, maxLength=220)
        available = quotes(facts)
        item = dict(type='string', enum=list(available)) if available else dict(type='string')
        if facts['version'] == SCOPED_VERSION:
            sources = finding_references(user['evidence'])
            finding['evidence_ids'] = dict(type='array', minItems=1, maxItems=2,
                                           items=dict(type='string', enum=list(sources)))
        else:
            finding['fact_ids'] = dict(type='array', maxItems=min(2, len(available)), items=item)
            finding['evidence_ids']['maxItems'] = 3
        findings['items']['required'] = list(finding)
    if role in ('reviewer_decide', 'decide'):
        bound(('reason', 'expected_effect'), 240)
        props['evidence_ids']['maxItems'] = 3
        if 'assessments' in props:
            item = props['assessments']['items']['properties']
            for key in ('rationale', 'warranted_rationale'):
                item[key].update(minLength=1, maxLength=160)
            item['evidence_ids']['maxItems'] = 3
    if role.endswith('revise'):
        bound(('prompt',), 600)
        if role == 'revise':
            props.pop('code')
            props['code_lines'] = dict(type='array', minItems=1, items=dict(type='string'))
            schema['required'] = list(props)
    return schema


def validate_response(role, body, result, schema):
    facts = body.get('public_evidence', body.get('evidence', {})).get('development_evidence')
    if facts is None or 'checked_facts' not in schema['properties']:
        return
    if not isinstance(result, dict):
        raise ContractError('Expected a structured role response')
    check_facts(result.get('checked_facts'), facts)
    # Enforce the same decoding bounds for a nonconforming or cached transport.
    from jsonschema import Draft202012Validator
    error = next(Draft202012Validator(schema).iter_errors(result), None)
    if error:
        raise ContractError(f"Invalid {role} output at {list(error.absolute_path)} ({error.validator})")
    if role == 'diagnose':
        findings = [expand_finding(row, body['evidence']) for row in result['findings']]
        check_witnesses(findings, facts, body.get('episode_witnesses', {}))


def revision_payload(component, result, *, current=None):
    """Materialize the role's model-authored edit against its bound parent, or decode a legacy full reply."""
    if current is not None:
        policy = apply_revision_edit(component, result.get('edit'), current)
    else:
        policy = {k: v for k, v in result.items() if k != 'checked_facts'}
    if component == 'evolver' and current is None:
        lines = policy.pop('code_lines', None)
        if (not isinstance(lines, list) or not lines
                or any(not isinstance(line, str) or '\n' in line or '\r' in line for line in lines)):
            raise ContractError('Return one indented Python source line per code_lines item')
        policy['code'] = '\n'.join(lines) + '\n'
    # Per-window IDs are valid citations in a revision receipt, never reusable instructions.
    if any(re.search(r'(?<![a-f0-9])[a-f0-9]{16}-[rsp]\d+\b', value)
           for value in policy.values() if isinstance(value, str)):
        raise ContractError('A reusable role strategy embeds a stage-specific development fact ID')
    return policy


POLICY_LANGUAGE = (
    "Write def propose(evidence, repairing), with plain functions only (at most 15 including propose), "
    "for/if, JSON values and comprehensions; no imports, while, recursion, callbacks, lambda, f-strings, "
    "defaults, annotations, tuple/dict unpacking of arguments, or private names. Allowed direct builtins: "
    + ', '.join(sorted(SAFE_CALLS - {'model_call'})) + ". Allowed direct methods: "
    + ', '.join(sorted(SAFE_METHODS)) + ". Narrow except types: " + ', '.join(sorted(EXCEPTION_NAMES))
    + ". No next, iter, getattr, model_call or on_event. New policies return exactly "
      "{'checked_facts': [...], 'hypothesis': 'English, untested strategy guidance'}. "
      "Evidence has development_evidence, public_evidence, role_phase and proposal_slot. Before primary "
      "screening family_scores contains learning only. After screening it can also contain parent and scored "
      "P slots. Never assume P1 or any candidate was scored. "
      "proposal_slot is an object with integer index and count. Return 1-3 distinct applicable checked facts "
      "(zero only if no facts are available). For example, loop over evidence['development_evidence']['records'] and copy id, family "
      "and 'success' if score == 1 else 'failure'. Family scores use str(successes)+'/'+str(tasks). "
      "Only checked_facts in this response may quote measured IDs. Never copy stage-specific IDs into reusable "
      "code or prompt; select live IDs at runtime. Use membership checks before optional lookups; "
      "do not use a missing key as zero or empty. Hypotheses can propose any permitted memory design."
)

POLICY_INTERFACE = (
    "Return code_lines as an array, one indented Python line per string. Do not prefix lines with dashes. "
    + POLICY_LANGUAGE
)


def strict_reads(code):
    """Admission probe only. A defaulted missing dictionary lookup in the exercised branch must surface."""
    tree = ast.parse(code)

    class Reads(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and node.func.attr == 'get'
                    and len(node.args) in (1, 2) and not node.keywords):
                return ast.copy_location(ast.Subscript(node.func.value, node.args[0], ast.Load()), node)
            return node
    return ast.unparse(Reads().visit(tree))
