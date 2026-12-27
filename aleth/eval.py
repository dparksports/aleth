"""Interpreter for running checked programs.

Not part of the kernel: running a program decides nothing.  It exists so that an agent
can sanity-check a program the kernel has accepted.  A program with errors or holes is
refused, because the kernel has not established that it is safe to run.

The primitives are the Python backend's own functions (emit.RUNTIME), so `run` and the code
`emit` produces cannot disagree about what a primitive computes.
"""
import math
from typing import Dict, List, Optional, Tuple

from aleth import emit as Em
from aleth import kernel as K
from aleth import syntax as Sx

DEPTH_LIMIT = 2000

_R: Dict[str, object] = {}
exec(compile(Em.RUNTIME, '<aleth runtime>', 'exec'), _R)
RUNTIME: Dict[str, object] = _R           # what each name of the runtime is bound to

# What each primitive computes, for `run`: the Python backend's own functions.
PRIMS: Dict[str, object] = {
    'abs': _R['_abs'], 'exp': math.exp, 'log': math.log, 'sqrt': math.sqrt,
    'rsqrt': _R['_rsqrt'], 'sigmoid': _R['_sigmoid'], 'tanh': math.tanh, 'relu': _R['_relu'],
    'toReal': _R['_float'], 'toRealPos': _R['_float'], 'round': _R['_round'],
    'sum': _R['_sum'], 'min': _R['_min'], 'max': _R['_max'], 'dot': _R['_dot'], 'norm': _R['_norm'],
    'vscale': _R['_vscale'], 'vadd': _R['_vadd'], 'matmul': _R['_matmul'], 'mvmul': _R['_mvmul'],
    'madd': _R['_madd'], 'mscale': _R['_mscale'], 'transpose': _R['_transpose'],
    'softmax': _R['_softmax'], 'msoftmax': _R['_msoftmax'],
}


class Fault(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def conforms(value: object, tau: Sx.Type, env: Dict[str, object], report: K.Report) -> Optional[str]:
    """Why `value` is not of type `tau`, or None when it is.  Sequences are checked element by element,
    so that a malformed argument is refused instead of breaking the interpreter."""
    b = K.base(tau)
    if isinstance(b, Sx.TyVec):
        if not isinstance(value, list):
            return 'it is not a sequence'
        try:
            n = ev(b.n, env, report, 0)
        except Fault:
            n = None
        if n is not None and len(value) != n:
            return 'it has %d element(s), not %d' % (len(value), n)
        for i, x in enumerate(value):
            why = conforms(x, b.elem, env, report)
            if why:
                return 'element %d: %s' % (i, why)
        return None
    if isinstance(tau, Sx.TyRefine):
        why = conforms(value, tau.base, env, report)
        if why:
            return why
        if not ev(tau.pred, dict(env, **{tau.name: value}), report, 0):
            return 'it does not satisfy `%s`' % Sx.show(tau.pred)
        return None
    if b is Sx.INT and not is_int(value):
        return 'it is not an integer'
    if b is Sx.REAL and not (is_int(value) or isinstance(value, float)):
        return 'it is not a real number'
    if b is Sx.BOOL and not isinstance(value, bool):
        return 'it is not a Boolean'
    if b is Sx.STR and not isinstance(value, str):
        return 'it is not text'
    return None


def run(report: K.Report, name: str, args: list) -> Tuple[object, str]:
    if report.errors:
        raise Fault('E-RUN', 'the program still has errors, so it has not been proved safe to run')
    if report.goals:
        raise Fault('E-RUN', 'the program still has holes, so it has not been proved safe to run')
    sig = report.sigs.get(name)
    if sig is None:
        raise Fault('E-RUN', 'nothing is named `%s`' % name)
    params, result = K.Checker.flatten(sig)
    if len(args) != len(params):
        raise Fault('E-ARITY', '`%s` takes %d argument(s), and %d were given' % (name, len(params), len(args)))
    env: Dict[str, object] = {}
    for k, ((pname, tau), value) in enumerate(zip(params, args)):
        why = conforms(value, tau, env, report)
        if why:
            raise Fault('E-PRE', 'argument %d of `%s` is not a %s: %s' % (k + 1, name, Sx.show_type(tau), why))
        if pname is not None:
            env[pname] = value
    if name in report.consts:
        return ev(report.consts[name], {}, report, 0), Sx.show_type(result)
    return call(report, name, args, 0), Sx.show_type(result)


def call(report: K.Report, name: str, args: list, depth: int) -> object:
    if depth >= DEPTH_LIMIT:
        raise Fault('E-DEPTH', 'stopped after %d nested calls of `%s`' % (DEPTH_LIMIT, name))
    for clause in report.functions.get(name, []):
        if len(clause.params) != len(args):
            continue
        env = dict(zip(clause.params, args))
        if clause.guard is None or ev(clause.guard, env, report, depth):
            return ev(clause.body, env, report, depth + 1)
    if name in report.functions:
        raise Fault('E-RUN', 'no clause of `%s` matches these arguments (the kernel should have proved coverage)' % name)
    if name in PRIMS:
        try:
            return PRIMS[name](*args)
        except (ValueError, OverflowError, ZeroDivisionError) as err:      # a precondition violated by float arithmetic
            raise Fault('E-RUN', 'the primitive `%s` failed on these values: %s' % (name, err))
    if name in report.prims:
        raise Fault('E-RUN', 'the primitive `%s` is only a contract: the interpreter has no implementation of it' % name)
    raise Fault('E-RUN', 'nothing to run is named `%s`' % name)


def apply_function(report: K.Report, f: Sx.Expr, args: list, depth: int) -> object:
    """`f` as the function of a form: it must be a name."""
    if not isinstance(f, Sx.Var):
        raise Fault('E-RUN', 'a form must be given a named function')
    return call(report, f.name, args, depth)


def form(report: K.Report, name: str, a: List[Sx.Expr], env: Dict[str, object], depth: int) -> object:
    if name == 'map':
        return [apply_function(report, a[0], [x], depth) for x in ev(a[1], env, report, depth)]
    if name == 'zipWith':
        u, v = ev(a[1], env, report, depth), ev(a[2], env, report, depth)
        return [apply_function(report, a[0], [x, y], depth) for x, y in zip(u, v)]
    if name == 'fold':
        acc = ev(a[1], env, report, depth)
        for x in ev(a[2], env, report, depth):
            acc = apply_function(report, a[0], [acc, x], depth)
        return acc
    if name == 'tabulate':
        return [apply_function(report, a[1], [i], depth) for i in range(ev(a[0], env, report, depth))]
    if name == 'slice':
        return ev(a[0], env, report, depth)[ev(a[1], env, report, depth):ev(a[2], env, report, depth)]
    return ev(a[0], env, report, depth) + ev(a[1], env, report, depth)            # concat


def ev(e: Sx.Expr, env: Dict[str, object], report: K.Report, depth: int) -> object:
    if isinstance(e, Sx.IntLit):
        return e.n
    if isinstance(e, Sx.RealLit):
        return e.value
    if isinstance(e, Sx.BoolLit):
        return e.b
    if isinstance(e, Sx.StrLit):
        return e.s
    if isinstance(e, Sx.Var):
        if e.name in env:
            return env[e.name]
        if e.name in report.consts:
            return ev(report.consts[e.name], {}, report, depth)
        raise Fault('E-RUN', '`%s` has no value here' % e.name)
    if isinstance(e, Sx.Hole):
        raise Fault('E-RUN', 'the hole `?%s` is not filled' % e.name)
    if isinstance(e, Sx.Ann):
        return ev(e.expr, env, report, depth)
    if isinstance(e, Sx.VecLit):
        return [ev(x, env, report, depth) for x in e.elems]
    if isinstance(e, Sx.Index):
        v, i = ev(e.vec, env, report, depth), ev(e.idx, env, report, depth)
        if not isinstance(v, list) or not is_int(i) or not 0 <= i < len(v):
            raise Fault('E-RUN', 'the index of `%s` is out of range (the kernel should have ruled this out)' % Sx.show(e))
        return v[i]
    if isinstance(e, Sx.Un):
        v = ev(e.expr, env, report, depth)
        if e.op == '¬':
            return not v
        if e.op == '#':
            if not isinstance(v, list):
                raise Fault('E-RUN', '`#` needs a sequence')
            return len(v)
        return -v
    if isinstance(e, Sx.Bin):
        left = ev(e.left, env, report, depth)
        right = ev(e.right, env, report, depth)
        op = e.op
        if op == '+':
            return left + right
        if op == '−':
            return left - right
        if op == '·':
            return left * right
        if op in ('/', 'mod'):
            if right == 0 or (op == 'mod' and not (is_int(left) and is_int(right))):
                raise Fault('E-RUN', 'this division is not defined (the kernel should have ruled it out)')
            if is_int(left) and is_int(right):              # Euclidean: the remainder is never negative
                return (left - left % abs(right)) // right if op == '/' else left % abs(right)
            return left / right
        if op == '=':
            return left == right
        if op == '≠':
            return left != right
        if op == '<':
            return left < right
        if op == '≤':
            return left <= right
        if op == '>':
            return left > right
        if op == '≥':
            return left >= right
        if op == '∧':
            return bool(left) and bool(right)
        if op == '∨':
            return bool(left) or bool(right)
        if op == '→':
            return (not left) or bool(right)
        return bool(left) == bool(right)                   # ↔
    if isinstance(e, Sx.If):
        for cond, body in e.branches:
            if ev(cond, env, report, depth):
                return ev(body, env, report, depth)
        return ev(e.else_body, env, report, depth)
    if isinstance(e, Sx.Let):
        return ev(e.body, dict(env, **{e.name: ev(e.value, env, report, depth)}), report, depth)
    if isinstance(e, Sx.App):
        if not isinstance(e.head, Sx.Var):
            raise Fault('E-RUN', 'only named functions can be called')
        if e.head.name in K.FORMS and e.head.name not in report.functions:
            return form(report, e.head.name, e.args, env, depth)
        args = [ev(a, env, report, depth) for a in e.args]
        return call(report, e.head.name, args, depth)      # `call` counts the level
    raise Fault('E-RUN', 'cannot run `%s`' % Sx.show(e))
