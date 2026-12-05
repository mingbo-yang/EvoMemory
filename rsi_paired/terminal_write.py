"""Prove a limited public-input contradiction without running candidate code."""
import ast
from enum import Enum, auto

from phase1_codegen.protocol import FEEDBACK_CONTRACT_ID
from .workflow import ContractError, digest


EXPERIENCE_SOURCES = ('no_prior_experience', 'task_end', 'other_events')


def needs_terminal_history(hypothesis):
    return hypothesis.get('experience_source') == 'task_end'


def null_score_contract(packet):
    """Read only the environment contract placed in the packet by the host."""
    for section in ('inquiry', 'observations'):
        evidence = packet.get(section)
        if isinstance(evidence, dict):
            contract = evidence.get(FEEDBACK_CONTRACT_ID)
            if isinstance(contract, dict) and contract.get('availability') == 'always_null':
                return contract
    return None


class _Value(Enum):
    STATE = auto()
    EVENT = auto()
    EXPERIENCE = auto()
    SCORE = auto()
    OPAQUE = auto()


class _Unproven(Exception):
    """An expression or path lies outside the small proof language."""


class _TerminalPath:
    """Walk one guaranteed task_end path. Unknown branches, calls and writes stop proof."""

    def __init__(self, functions):
        self.functions = functions
        self.null_guard = None
        self.remaining = 6000

    def step(self):
        # Helper calls may repeat within the language's validated acyclic graph.
        self.remaining -= 1
        if self.remaining < 0:
            raise _Unproven

    def expression(self, node, names):
        self.step()
        match node:
            case ast.Name(id=name) if name in names:
                return names[name]
            case ast.Constant(value=value):
                return value
            case ast.Dict(keys=keys, values=values):
                keys = [self.expression(key, names) for key in keys]
                values = [self.expression(value, names) for value in values]
                if not all(isinstance(key, str) for key in keys):
                    raise _Unproven
                return dict(zip(keys, values))
            case ast.Subscript(value=base, slice=ast.Constant(value=str() as key)):
                return self.field(base, key, names, optional=False)
            case ast.Call(func=ast.Attribute(value=base, attr='get'),
                          args=[ast.Constant(value=str() as key), *default], keywords=[]) if len(default) <= 1:
                for arg in default:  # Even an unused default is evaluated by Python.
                    self.expression(arg, names)
                return self.field(base, key, names, optional=True)
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in self.functions:
                fn = self.functions[name]
                if len(args) == len(fn.args.args):
                    parameters = {param.arg: self.expression(arg, names) for param, arg in zip(fn.args.args, args)}
                    return self.function(fn, parameters)
        raise _Unproven

    def field(self, base, key, names, *, optional):
        owner = self.expression(base, names)
        if owner is _Value.EVENT:
            if key == 'type':
                return 'task_end'
            if key == 'experience':
                return _Value.EXPERIENCE
            if optional or key == 'session':
                return _Value.OPAQUE
        if owner is _Value.EXPERIENCE:
            if key == 'score':
                return _Value.SCORE
            if optional:
                return _Value.OPAQUE
        raise _Unproven

    def condition(self, node, names):
        match node:
            case ast.BoolOp(op=ast.Or(), values=values):
                return any(self.condition(value, names) for value in values)
            case ast.BoolOp(op=ast.And(), values=values):
                return all(self.condition(value, names) for value in values)
            case ast.UnaryOp(op=ast.Not(), operand=value):
                return not self.condition(value, names)
            case ast.Compare(left=left, ops=[op], comparators=[right]):
                a, b = self.expression(left, names), self.expression(right, names)
                if (a is _Value.SCORE and b is None) or (b is _Value.SCORE and a is None):
                    if isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
                        self.null_guard = node.lineno
                        return isinstance(op, (ast.Is, ast.Eq))
                if type(a) is type(b) is str and isinstance(op, (ast.Eq, ast.NotEq)):
                    return (a == b) == isinstance(op, ast.Eq)
            case _:
                if self.expression(node, names) is _Value.SCORE:
                    self.null_guard = node.lineno
                    return False
        raise _Unproven

    def function(self, fn, names):
        statements = list(reversed(fn.body))
        while statements:
            node = statements.pop()
            self.step()
            match node:
                case ast.Assign(targets=[ast.Name(id=name)], value=value):
                    names[name] = self.expression(value, names)
                case ast.If(test=test, body=yes, orelse=no):
                    branch = yes if self.condition(test, names) else no
                    statements.extend(reversed(branch))
                case ast.Return(value=value):
                    return self.expression(value, names)
                case _:
                    raise _Unproven
        raise _Unproven


def unreachable_terminal_write(source, packet):
    """For admitted source, report the null guard line if task_end always leaves state unchanged."""
    if not null_score_contract(packet):
        return None
    functions = {fn.name: fn for fn in ast.parse(source).body}
    path = _TerminalPath(functions)
    try:
        result = path.function(functions['on_event'],
                               dict(state=_Value.STATE, event=_Value.EVENT, context=_Value.OPAQUE))
    except (_Unproven, RecursionError):
        return None
    if isinstance(result, dict) and result.get('state') is _Value.STATE:
        return path.null_guard
    return None


def check_terminal_write(source, hypothesis, packet):
    """Reject only an explicitly required origin contradicted by the public input contract."""
    if not needs_terminal_history(hypothesis):
        return
    line = unreachable_terminal_write(source, packet)
    if line is not None:
        environment = null_score_contract(packet)['environment']
        raise ContractError(
            f"The hypothesis relies on prior experience populated at task_end. In {environment}, "
            f"task_end.experience.score is always null. The null test on line {line} "
            "lies on a terminal path that always returns the unmodified input state. Implement "
            "the declared history source using public experience. Missing feedback is not a measured zero.",
            draft=source)


def parent_terminal_evidence(source, banks, inquiry):
    """Give both roles the inherited writer's proven behavior and current snapshot facts."""
    line = unreachable_terminal_write(source, {'inquiry': inquiry})
    if line is None:
        return None
    return dict(source_hash=digest(source), score_guard_line=line,
                finding='task_end always returns the incoming persistent state unchanged. '
                        'A proposal using prior episodes must identify how its history is populated, '
                        'including inherited code and other events.',
                empty_json_object_by_family={family: bank['state_wire'] == '{}'
                    for family, bank in banks.items() if isinstance(bank, dict) and isinstance(bank.get('state_wire'), str)})
