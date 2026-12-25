"""Interpreter for running checked programs.

Not part of the kernel: running a program decides nothing.  It exists so that an agent
can sanity-check a program the kernel has accepted.  A program with errors or holes is
refused, because the kernel has not established that it is safe to run.
"""
from typing import Dict, Tuple

from aleth import kernel as K
from aleth import syntax as Sx

DEPTH_LIMIT = 2000


class Fault(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def euclid_div(a: int, b: int) -> int:
    """Quotient with a non-negative remainder:  a = b·(a / b) + a mod b  and  0 ≤ a mod b < |b|."""
    return (a - a % abs(b)) // b


def euclid_mod(a: int, b: int) -> int:
    return a % abs(b)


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
    checker = K.Checker([])
    for (pname, tau), value in zip(params, args):
        for hyp in checker.refine_hyp(tau, pname or '_'):
            binder = tau.name if isinstance(tau, Sx.TyRefine) else '_'
            if not ev(hyp, dict(env, **{binder: value}), report, 0):
                raise Fault('E-PRE', 'argument %d of `%s` violates its condition `%s`' % (len(env) + 1, name, Sx.show_type(tau)))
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
    raise Fault('E-RUN', 'no clause of `%s` matches these arguments' % name)


def ev(e: Sx.Expr, env: Dict[str, object], report: K.Report, depth: int) -> object:
    if isinstance(e, Sx.IntLit):
        return e.n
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
    if isinstance(e, Sx.Un):
        v = ev(e.expr, env, report, depth)
        return (not v) if e.op == '¬' else -v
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
            if right == 0:
                raise Fault('E-RUN', 'division by zero (the kernel should have ruled this out)')
            return euclid_div(left, right) if op == '/' else euclid_mod(left, right)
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
        return bool(left) == bool(right)                       # ↔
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
        args = [ev(a, env, report, depth) for a in e.args]
        if not args and e.head.name in report.consts:
            return ev(report.consts[e.head.name], env, report, depth)
        return call(report, e.head.name, args, depth)          # `call` counts the level
    raise Fault('E-RUN', 'cannot run this expression')
