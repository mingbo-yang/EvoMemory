"""Registered output contract shared by Reviewer and Evolver generation and receipt verification."""
import ast
import re

from .workflow import ContractError, RoleInputError, _read, digest

ROLE_OUTPUT_CONTRACT = 'self-role-v2'
ROLE_CORRECTIONS_PER_ROUND = 1
SELF_OUTPUT_ROLES = ('decide', 'reviewer_decide', 'reviewer_revise', 'revise')
WINDOW_POLICY = dict(policy='remaining_context_after_chat_template', roles=list(SELF_OUTPUT_ROLES))


def applies(role, body):
    return role in SELF_OUTPUT_ROLES and body.get('role_output_contract') == ROLE_OUTPUT_CONTRACT


def output_allowance(role, context, prompt, initial_reserve, *, correction):
    """Corrections may use the remaining window even when their feedback overlaps the initial reserve."""
    minimum = 1 if correction else initial_reserve
    if context - prompt < minimum:
        raise RoleInputError(f'{role} input requires {prompt} tokens with {minimum} reserved; limit {context}',
                             draft=dict(context=context, prompt=prompt, minimum=minimum))
    return context - prompt


def correction_reason(message):
    # Keep the full failed response in its receipt and bound the feedback on the next request.
    return " ".join(message.split())[:240] or "Invalid role output"


def revision_edit_schema(role, fact_schema):
    def obj(fields):
        return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)

    prompt = dict(type='string', minLength=1, maxLength=600)
    edit = obj({'prompt': prompt})
    if role == 'revise':
        # The host owns the fixed entry signature. The first statement is required.
        # Subsequent physical lines may define any permitted helper at module scope.
        source = obj(dict(first_statement=dict(type='string', pattern=r'^[^ \t\r\n#][^\r\n]*$'),
                          remaining_lines=dict(type='array', items=dict(type='string', pattern=r'^[^\r\n]*$'))))
        edit = dict(anyOf=[edit, obj({'source': source}), obj({'prompt': prompt, 'source': source})])
    return obj(dict(edit=edit, checked_facts=fact_schema))


def _strategy_ast(source):
    tree = ast.parse(source)
    # Bare literals and pass cannot change role guidance. Restricted policies cannot
    # introspect docstrings. Keep the rest of the AST, including calls as statements.
    for node in ast.walk(tree):
        for _, field in ast.iter_fields(node):
            if isinstance(field, list):
                field[:] = [part for part in field if not isinstance(part, ast.Pass)
                            and not (isinstance(part, ast.Expr) and isinstance(part.value, ast.Constant))]
    return ast.dump(tree)


def apply_revision_edit(component, edit, current):
    old = current['propose'] if component == 'evolver' else {'prompt': current['prompt']}
    allowed = {'prompt', 'source'} if component == 'evolver' else {'prompt'}
    if not isinstance(edit, dict) or not edit or not edit.keys() <= allowed:
        raise ContractError('Supply a prompt or source edit for the selected role')
    policy = dict(old)
    if 'prompt' in edit:
        prompt = edit['prompt']
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 600:
            raise ContractError('The revised prompt must contain an instruction of at most 600 characters')
        policy['prompt'] = prompt.strip()
    if 'source' in edit:
        source = edit['source']
        if not isinstance(source, dict) or set(source) != {'first_statement', 'remaining_lines'}:
            raise ContractError('A source edit must include its first statement and remaining lines')
        first, lines = source['first_statement'], source['remaining_lines']
        if (not isinstance(first, str) or not re.fullmatch(r'[^ \t\r\n#][^\r\n]*', first)
                or not isinstance(lines, list)
                or any(not isinstance(line, str) or '\n' in line or '\r' in line for line in lines)):
            raise ContractError('Supply one executable first statement and one physical source line per item')
        policy['code'] = '\n'.join(['def propose(evidence, repairing):', '    ' + first, *lines]) + '\n'
        if len(policy['code'].encode()) > 8192:
            raise ContractError('Proposal policy source exceeds 8192 bytes')
    changed = ' '.join(old['prompt'].split()) != ' '.join(policy['prompt'].split())
    if 'source' in edit:
        try:
            code_changed = _strategy_ast(old['code']) != _strategy_ast(policy['code'])
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise ContractError('Invalid proposed Python source: ' + str(exc)) from exc
        if not code_changed:
            policy['code'] = old['code']
        changed |= code_changed
    if not changed:
        raise ContractError('Self-revision made no change to the current strategy; change the prompt instruction or executable code')
    return policy


REVISION_EDIT_GUIDE = (
    'Return checked_facts and an edit object. Edit only the part you intend to change. '
    'For a new reusable instruction, set edit.prompt to its full new English text (1-600 characters). '
    'Keep measured fact IDs only in checked_facts. A copy, whitespace or comments alone do not revise a strategy.'
)
SOURCE_EDIT_GUIDE = (
    'To change code, set edit.source.first_statement to the first Python statement of propose without '
    'indentation. The host inserts def propose(evidence, repairing): and four leading spaces on that line. '
    'Put subsequent physical lines, with full indentation, in edit.source.remaining_lines, including any '
    'permitted top-level helper definitions after propose. Omit source to keep the exact current code, or '
    'omit prompt to keep the exact current prompt. Change both only when needed.'
)


def role_job(journal, adapter, kind, role, binding, callback):
    """Journal the effective result, first model output and any single shared correction separately."""
    job = f"{kind}/{role}"
    if getattr(adapter, "role_output_contract", None) != ROLE_OUTPUT_CONTRACT:
        return journal.job(job, binding, lambda: callback(None))

    def execute(error):
        try:
            return callback(error)
        except ContractError as exc:
            if getattr(adapter, "role_response_received", True) is False:
                raise RoleInputError(str(exc), draft=exc.draft) from exc
            raise

    def run():
        first = "role_outputs/" + job
        try:
            return journal.job(first, binding, lambda: execute(None))
        except RoleInputError:
            raise
        except ContractError as exc:
            if (kind == "self_revisions"
                    and (journal.root / "jobs/role_corrections" / role / "self_decisions").exists()):
                raise
            failure = _read(journal.root / "jobs" / first / "result.json")["outcome"]
            reason = correction_reason(str(exc))
            repair_binding = [job, binding, digest(failure), reason]
            return journal.job(f"role_corrections/{role}/{kind}", repair_binding, lambda: execute(reason))

    return journal.job(job, binding, run)
