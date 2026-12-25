"""Type checker and obligation generator.

Trusted kernel component, together with solve.py.  Everything else in the system
(hole fillers, repair generators, the agent) may propose anything; nothing is
accepted until this module has checked it.

What it guarantees for a program with no errors and no holes
    * every expression is well typed, and every guard is a Boolean condition;
    * every clause guard is a Boolean condition;
    * the clauses of each function cover every input admitted by its parameters;
    * inside each clause, the parameter refinements and the guard are known;
    * every call receives arguments satisfying the callee's preconditions;
    * every result satisfies the refinement in the signature;
    * every recursive call makes a declared (or some) parameter strictly smaller,
      so every function terminates;
    * division never divides by zero.

How obligations arise
    A refinement type {x : τ | P} is a condition carried by the data.  Whenever a
    value of type σ is used where {x : τ | Q} is expected, the kernel asks the
    decision procedure whether (what is known about the value) ⇒ Q[x := value].
    Path conditions (clause guards, branches of `if`) are hypotheses.
"""
from typing import Dict, List, Optional, Set, Tuple

from aleth import solve as S
from aleth import syntax as Sx

CMP_OPS = ('=', '≠', '<', '≤', '>', '≥')
BOOL_OPS = ('∧', '∨', '→', '↔')


def mk(op: str, left: Sx.Expr, right: Sx.Expr) -> Sx.Expr:
    return Sx.Bin(op, left, right, Sx.ZERO_SPAN)


def conj(parts: List[Sx.Expr]) -> Sx.Expr:
    parts = list(parts)
    return parts[0] if len(parts) == 1 else (mk('∧', parts[0], conj(parts[1:])) if parts else Sx.BoolLit(True, Sx.ZERO_SPAN))


def disj(parts: List[Sx.Expr]) -> Sx.Expr:
    parts = list(parts)
    return parts[0] if len(parts) == 1 else (mk('∨', parts[0], disj(parts[1:])) if parts else Sx.BoolLit(False, Sx.ZERO_SPAN))


def neg(e: Sx.Expr) -> Sx.Expr:
    return Sx.Un('¬', e, Sx.ZERO_SPAN)


def named(name: str) -> Sx.Expr:
    return Sx.Var(name, Sx.ZERO_SPAN)


def conjuncts(e: Sx.Expr) -> List[Sx.Expr]:
    """The ∧-conjuncts of a condition."""
    if isinstance(e, Sx.Bin) and e.op == '∧':
        return conjuncts(e.left) + conjuncts(e.right)
    return [e]


class Problem(Exception):
    """A type error, which stops the checking of the current clause."""

    def __init__(self, code: str, message: str, span: Optional[Sx.Span]) -> None:
        super().__init__(message)
        self.code, self.message, self.span = code, message, span


# ------------------------------------------------------------------ logic translation


class NotLogic(Exception):
    def __init__(self, reason: str, hole: bool = False) -> None:
        super().__init__(reason)
        self.reason, self.hole = reason, hole


ONE = S.P(1)


def cmp_form(op: str, a: S.Poly, b: S.Poly) -> S.Formula:
    if op == '=':
        return S.eq(a, b)
    if op == '≠':
        return S.NOT(S.eq(a, b))
    if op == '≤':
        return S.le(a, b)
    if op == '≥':
        return S.le(b, a)
    if op == '<':                                         # over ℤ: a < b  is  a + 1 ≤ b
        return S.le(S.p_add(a, ONE), b)
    return S.le(S.p_add(b, ONE), a)                       # >


class Logic:
    """Turns surface terms into solver formulas and polynomials.

    Integer division and remainder by a *constant* stay inside the decidable fragment:
    each occurrence introduces two auxiliary variables tied to the dividend by
    side constraints (a = c·q + r with 0 ≤ r < |c|).

    A call is a fixed unknown value.  Functions here are total and have no effects, so
    the same call always denotes the same number; the solver can rely on that identity
    while knowing nothing else about the value.  This is what lets a function's declared
    result condition be used at a call site.
    """

    def __init__(self, consts: Dict[str, Sx.Expr], avoid: Set[str], shadow: Set[str]) -> None:
        # `shadow` holds the names of locals in scope: a local named like a constant hides the constant.
        self.consts, self.avoid, self.shadow = consts, avoid, shadow
        self.extra: List[S.Formula] = []
        self.aux: Dict[Tuple[str, int], Tuple[str, str]] = {}
        self.opaque: Dict[str, str] = {}
        self.count = 0

    def opaque_var(self, e: Sx.Expr) -> str:
        if any(isinstance(x, Sx.Hole) for x in Sx.walk(e)):
            raise NotLogic('the condition mentions a hole that is not filled yet', hole=True)
        key = Sx.show(e)
        if key not in self.opaque:
            self.count += 1
            self.opaque[key] = '$u%d' % self.count
        return self.opaque[key]

    def poly(self, e: Sx.Expr) -> S.Poly:
        if isinstance(e, Sx.IntLit):
            return S.P(e.n)
        if isinstance(e, Sx.Var):
            return self.poly(self.consts[e.name]) if e.name in self.consts and e.name not in self.shadow else S.P(0, {e.name: 1})
        if isinstance(e, Sx.Un) and e.op == '−':
            return S.p_neg(self.poly(e.expr))
        if isinstance(e, Sx.Bin):
            if e.op == '+':
                return S.p_add(self.poly(e.left), self.poly(e.right))
            if e.op == '−':
                return S.p_sub(self.poly(e.left), self.poly(e.right))
            if e.op == '·':
                a, b = self.poly(e.left), self.poly(e.right)
                if not a[0]:
                    return S.p_scale(b, a[1])
                if not b[0]:
                    return S.p_scale(a, b[1])
                raise NotLogic('a product of two varying terms is not linear')
            if e.op in ('/', 'mod'):
                c = self.poly(e.right)
                if c[0]:
                    raise NotLogic('division by a varying divisor')
                k = c[1]
                if k == 0:
                    raise NotLogic('division by zero')
                base = self.poly(e.left)
                key = (Sx.show(e.left), k)
                if key not in self.aux:
                    self.count += 1
                    self.aux[key] = ('$q%d' % self.count, '$r%d' % self.count)
                    q, r = self.aux[key]
                    self.extra.append(S.eq(base, S.P(0, {q: k, r: 1})))
                    self.extra.append(S.le(S.P(0), S.P(0, {r: 1})))
                    self.extra.append(S.le(S.P(0, {r: 1}), S.P(abs(k) - 1)))
                q, r = self.aux[key]
                return S.P(0, {q: 1} if e.op == '/' else {r: 1})
        if isinstance(e, Sx.Ann):
            if isinstance(e.type, Sx.TyRefine):
                self.extra.append(self.form(Sx.subst(e.type.pred, e.type.name, e.expr, self.avoid)))
            return self.poly(e.expr)
        if isinstance(e, Sx.Let):
            return self.poly(Sx.subst(e.body, e.name, e.value, self.avoid))
        if isinstance(e, Sx.App):
            return S.P(0, {self.opaque_var(e): 1})
        raise self._why(e)

    def form(self, e: Sx.Expr) -> S.Formula:
        if isinstance(e, Sx.BoolLit):
            return S.TRUE if e.b else S.FALSE
        if isinstance(e, Sx.Var):
            return self.form(self.consts[e.name]) if e.name in self.consts and e.name not in self.shadow else S.bv(e.name)
        if isinstance(e, Sx.Un) and e.op == '¬':
            return S.NOT(self.form(e.expr))
        if isinstance(e, Sx.Bin):
            l, r = e.left, e.right
            if e.op == '∧':
                return S.and_all([self.form(l), self.form(r)])
            if e.op == '∨':
                return S.or_all([self.form(l), self.form(r)])
            if e.op == '→':
                return S.IMPLIES(self.form(l), self.form(r))
            if e.op == '↔':
                return S.IFF(self.form(l), self.form(r))
            if e.op in CMP_OPS:
                try:
                    return cmp_form(e.op, self.poly(l), self.poly(r))
                except NotLogic as why:
                    if e.op in ('=', '≠') and not why.hole:
                        try:
                            fl, fr = self.form(l), self.form(r)
                        except NotLogic:
                            raise why
                        return S.IFF(fl, fr) if e.op == '=' else S.NOT(S.IFF(fl, fr))
                    raise
        if isinstance(e, Sx.If):
            parts, path = [], []
            for cond, body in e.branches:
                parts.append(S.and_all(path + [self.form(cond), self.form(body)]))
                path = path + [S.NOT(self.form(cond))]
            parts.append(S.and_all(path + [self.form(e.else_body)]))
            return S.or_all(parts)
        if isinstance(e, Sx.Ann):
            return self.form(e.expr)
        if isinstance(e, Sx.Let):
            return self.form(Sx.subst(e.body, e.name, e.value, self.avoid))
        if isinstance(e, Sx.App):
            return S.bv(self.opaque_var(e))
        raise self._why(e)

    @staticmethod
    def _why(e: Sx.Expr) -> NotLogic:
        if isinstance(e, Sx.Hole):
            return NotLogic('the condition mentions a hole that is not filled yet', hole=True)
        if isinstance(e, Sx.StrLit):
            return NotLogic('text values cannot be reasoned about by the checker')
        if isinstance(e, Sx.App):
            return NotLogic('a call in the condition depends on a hole')
        if isinstance(e, Sx.If):
            return NotLogic('an `if` inside a condition cannot be unfolded by the checker')
        return NotLogic('this term is outside the checker’s decidable fragment')


# ------------------------------------------------------------------ reports


class Diag:
    def __init__(self, code: str, message: str, span: Optional[Sx.Span], **fields) -> None:
        self.code, self.message, self.span, self.fields = code, message, span, fields

    def to_dict(self, symbol: Optional[str]) -> dict:
        out = {'code': self.code, 'message': self.message, 'symbol': symbol,
               'at': self.span.as_dict() if self.span is not None else None}
        out.update(self.fields)
        return out


class Goal:
    def __init__(self, name: str, span: Sx.Span, tau: Sx.Type, ctx: 'Ctx', symbol: str) -> None:
        self.name, self.span, self.tau, self.ctx, self.symbol = name, span, tau, ctx, symbol

    def to_dict(self) -> dict:
        return {
            'id': self.name,
            'symbol': self.symbol,
            'at': self.span.as_dict(),
            'type': Sx.show_type(self.tau),
            'locals': [{'name': n, 'type': Sx.show_type(t), 'defined_as': Sx.show(self.ctx.defs[n]) if n in self.ctx.defs else None}
                       for n, t in self.ctx.types.items()],
            'hypotheses': [Sx.show(h) for h in self.ctx.hyps],
        }


ADVICE = {
    'done': 'All conditions are established. Stop editing this file.',
    'goals': 'Fill each hole with `aleth fill`, or let the checker compute a value with `aleth calc`. Re-check after every edit.',
    'errors': 'Fix the errors first. Repairs that list an `apply` command can be made with `aleth repair`. Re-check after every edit.',
}


class Report:
    def __init__(self, decls: List[Sx.Decl], diags: List[Diag], goals: List[Goal],
                 sigs: Dict[str, Sx.Type], functions: Dict[str, List[Sx.Clause]], consts: Dict[str, Sx.Expr]) -> None:
        self.decls, self.diags, self.goals, self.sigs, self.functions, self.consts = decls, diags, goals, sigs, functions, consts

    @property
    def errors(self) -> List[Diag]:
        return [d for d in self.diags if d.code.startswith('E-')]

    @property
    def state(self) -> str:
        if self.errors:
            return 'errors'
        return 'goals' if self.goals else 'done'

    def to_dict(self, file: Optional[str] = None, digest: Optional[str] = None) -> dict:
        diagnostics = []
        for d in self.diags:
            item = d.to_dict(getattr(d, 'symbol', None))
            # A repair that can be made automatically comes with the exact command that makes it.
            if file is not None and digest is not None and d.span is not None:
                for rep in item.get('repairs', []):
                    if rep.get('kind') in ('split', 'catch_all'):
                        rep['apply'] = 'aleth repair %s --code %s --at %d:%d --with %s --expect-hash %s' % (
                            file, d.code, d.span.line, d.span.col, rep['id'], digest)
            diagnostics.append(item)
        out: dict = {'state': self.state, 'advice': ADVICE[self.state],
                     'diagnostics': diagnostics,
                     'goals': [g.to_dict() for g in self.goals]}
        if file is not None:
            out['file'] = file
        if digest is not None:
            out['hash'] = digest
        return out


class Ctx:
    """What is known at a point in a program: local names and their types, and conditions that hold."""
    __slots__ = ('types', 'hyps', 'defs')

    def __init__(self, types: Dict[str, Sx.Type], hyps: List[Sx.Expr], defs: Dict[str, Sx.Expr]) -> None:
        self.types, self.hyps, self.defs = types, hyps, defs

    def with_hyps(self, more: List[Sx.Expr]) -> 'Ctx':
        return Ctx(self.types, self.hyps + list(more), self.defs)


# ------------------------------------------------------------------ the checker


class Checker:
    def __init__(self, decls: List[Sx.Decl]) -> None:
        self.decls = decls
        self.names = Sx.program_names(decls)
        self.diags: List[Diag] = []
        self.goals: List[Goal] = []
        self.goal_ids: Set[str] = set()
        self.sigs: Dict[str, Sx.Type] = {}
        self.consts: Dict[str, Sx.Expr] = {}
        self.defined: Set[str] = set()
        self.current: Optional[str] = None
        self.params: List[Tuple[Optional[str], Sx.Type]] = []
        self.clause_params: List[str] = []
        self.measure_idx: List[int] = []
        self.measure_names: List[str] = []
        self.made_holes = 0

    # -- diagnostics

    def diag(self, code: str, message: str, span: Optional[Sx.Span] = None, **fields) -> Diag:
        d = Diag(code, message, span, **fields)
        d.symbol = self.current  # type: ignore[attr-defined]
        self.diags.append(d)
        return d

    def known(self, ctx: Ctx) -> List[str]:
        return [Sx.show(h) for h in ctx.hyps]

    def new_hole(self) -> str:
        while True:
            self.made_holes += 1
            name = 'h_%d' % self.made_holes
            if name not in self.names:
                return name

    def split_repair(self, span: Sx.Span, condition: str) -> dict:
        hole = self.new_hole()
        return {'id': 'r2', 'kind': 'split',
                'description': 'replace the expression with `if %s then <the expression> else ?%s`. '
                               'The condition then holds in the first branch; the other case becomes a new hole.' % (condition, hole),
                'on': span.as_dict(), 'condition': condition, 'new_hole': hole}

    # -- deciding conditions

    def decide(self, ctx: Ctx, goal: Sx.Expr) -> Tuple[str, object]:
        """('valid', None) | ('pending', None) when a hole is involved | ('unknown', why) | ('invalid', counterexample)."""
        logic = Logic(self.consts, self.names | set(ctx.types), set(ctx.types))
        try:
            hyps = [logic.form(h) for h in ctx.hyps]
            g = logic.form(goal)
        except NotLogic as why:
            return ('pending', None) if why.hole else ('unknown', why.reason)
        try:
            status, model = S.satisfiable(S.and_all(hyps + logic.extra + [S.NOT(g)]))
        except S.Unknown:
            return ('unknown', 'the condition is beyond the checker’s search budget')
        if status == 'unsat':
            return ('valid', None)
        if logic.opaque:
            # A call was treated as an unknown value, so the solver's example is not a real input.
            return ('unknown', 'the condition depends on the result of a call, which the checker cannot compute here')
        counterexample = {}
        for name, tau in ctx.types.items():
            base = self.base(tau)
            if isinstance(base, Sx.TyBase):
                counterexample[name] = model.get(name, False if base is Sx.BOOL else 0)
        return ('invalid', counterexample)

    def obligation(self, ctx: Ctx, goal: Sx.Expr, span: Optional[Sx.Span], code: str, needed: str, message: str,
                   split: Optional[Sx.Span] = None) -> str:
        status, info = self.decide(ctx, goal)
        if status in ('valid', 'pending'):
            return status
        if status == 'unknown':
            self.diag('E-FRAGMENT', message + ' The checker cannot decide it: %s.' % info, span, needed=needed)
            return status
        repairs = []
        if split is not None:
            repairs.append(self.split_repair(split, needed))
        repairs.append({'id': 'r1', 'kind': 'guard',
                        'description': 'make the condition part of the guard of the enclosing clause (`| g ∧ %s`) and add clauses for the inputs it excludes.' % needed})
        self.diag(code, message, span, needed=needed, known=self.known(ctx), counterexample=info, repairs=repairs)
        return status

    # -- program structure

    def run(self) -> Report:
        for d in self.decls:
            if isinstance(d, Sx.Sig):
                if d.name in self.sigs:
                    self.current = None
                    self.diag('E-DUP', '`%s` is declared twice' % d.name, d.span)
                self.sigs[d.name] = d.type
        self.current = None
        for d in self.decls:
            if isinstance(d, Sx.Sig):
                try:
                    self.check_type_wf(d.type, {}, d.span)
                except Problem as p:
                    self.diag(p.code, p.message, p.span)
        functions: Dict[str, List[Sx.Clause]] = {}
        i = 0
        while i < len(self.decls):
            d = self.decls[i]
            if not isinstance(d, Sx.Clause):
                i += 1
                continue
            group = [d]
            i += 1
            while i < len(self.decls) and isinstance(self.decls[i], Sx.Clause) and self.decls[i].name == d.name:
                group.append(self.decls[i])
                i += 1
            measure = None
            if i < len(self.decls) and isinstance(self.decls[i], Sx.Measure):
                measure = self.decls[i]
                i += 1
            if d.name in self.defined:
                self.current = None
                self.diag('E-ORDER', 'the clauses of `%s` must be consecutive and follow its signature' % d.name, d.span)
                continue
            functions[d.name] = group
            self.check_group(d.name, group, measure)
            self.defined.add(d.name)
        self.current = None
        return Report(self.decls, self.diags, self.goals, self.sigs, functions, self.consts)

    def check_type_wf(self, t: Sx.Type, bound: Dict[str, Sx.Type], span: Optional[Sx.Span]) -> None:
        """Every name in a type must be bound by an enclosing binder or be a declared constant."""
        if isinstance(t, Sx.TyBase):
            return
        if isinstance(t, Sx.TyFun):
            self.check_type_wf(t.ptype, bound, span)
            inner = dict(bound)
            if t.param is not None:
                inner[t.param] = t.ptype
            self.check_type_wf(t.rtype, inner, span)
            return
        if isinstance(t, Sx.TyRefine):
            if not isinstance(t.base, Sx.TyBase):
                raise Problem('E-TYPE', 'a refinement narrows ℤ, 𝔹 or 𝕊', span)
            constants = self.zero_arg_constants()
            for name in Sx.free_vars(t.pred) - {t.name}:
                if name not in bound and name not in constants:
                    raise Problem('E-TYPE', '`%s` in a type is not bound here. A type may mention its own binders '
                                             'and constants declared with a signature.' % name, span)
            if any(isinstance(x, Sx.Hole) for x in Sx.walk(t.pred)):
                raise Problem('E-TYPE', 'a type cannot contain a hole', span)
            env: Dict[str, Sx.Type] = {n: self.sigs[n] for n in constants}
            env.update(bound)
            env[t.name] = t.base
            previous, self.current = self.current, None
            try:
                self.check(t.pred, Sx.BOOL, Ctx(env, [], {}))
            except Problem as p:
                raise Problem('E-TYPE', 'the condition of a refinement must be a 𝔹 condition: %s' % p.message, span)
            finally:
                self.current = previous
            return
        raise Problem('E-TYPE', 'not a type', span)

    def zero_arg_constants(self) -> Set[str]:
        return {n for n, t in self.sigs.items() if not isinstance(t, Sx.TyFun)}

    @staticmethod
    def base(t: Sx.Type) -> Sx.Type:
        while isinstance(t, Sx.TyRefine):
            t = t.base
        return t

    @staticmethod
    def flatten(t: Sx.Type) -> Tuple[List[Tuple[Optional[str], Sx.Type]], Sx.Type]:
        params: List[Tuple[Optional[str], Sx.Type]] = []
        while isinstance(t, Sx.TyFun):
            name = t.param or (t.ptype.name if isinstance(t.ptype, Sx.TyRefine) else None)
            params.append((name, t.ptype))
            t = t.rtype
        return params, t

    def refine_hyp(self, tau: Sx.Type, name: str) -> List[Sx.Expr]:
        if isinstance(tau, Sx.TyRefine):
            return [Sx.subst(tau.pred, tau.name, named(name), self.names)]
        return []

    # -- one function

    def check_group(self, name: str, clauses: List[Sx.Clause], measure: Optional[Sx.Measure]) -> None:
        sig = self.sigs.get(name)
        if sig is None:
            self.diag('E-SIG', '`%s` has no signature. Declare its type first: `%s : …`' % (name, name), clauses[0].span)
            return
        self.current = name
        self.params = []
        if not isinstance(sig, Sx.TyFun):
            first = clauses[0]
            if len(clauses) > 1 or first.params or first.guard is not None:
                self.diag('E-TYPE', '`%s` is a constant: it takes no parameters and no guard' % name, first.span)
            else:
                try:
                    self.current = None                     # a constant may not refer to itself
                    self.check(first.body, sig, Ctx({}, [], {}))
                    self.current = name
                    self.consts[name] = first.body
                except Problem as p:
                    self.current = name
                    self.diag(p.code, p.message, p.span)
            return
        params, result = self.flatten(sig)
        self.params = params
        self.measure_idx = []
        self.measure_names = []
        if measure is not None:
            names0 = clauses[0].params
            for m in measure.names:
                if m not in names0:
                    self.diag('E-MEASURE', '`%s` in the decreasing line is not a parameter of the first clause of `%s`' % (m, name), measure.span)
                    self.measure_idx = []
                    break
                self.measure_idx.append(names0.index(m))
                self.measure_names.append(m)
        ctxs: List[Ctx] = []
        guards: List[Optional[Sx.Expr]] = []
        for idx, cl in enumerate(clauses):
            self.current = name
            try:
                ctxs.append(self.check_clause(name, params, result, cl, guards))
            except Problem as p:
                ctxs.append(Ctx({}, [], {}))
                self.diag(p.code, p.message, p.span)
            guards.append(cl.guard)
        self.current = name
        if not any(g is None for g in guards) and all(c.types for c in ctxs):
            goal = disj([g for g in guards if g is not None])
            status, info = self.decide(ctxs[0], goal)
            if status == 'invalid':
                last = clauses[-1]
                hole = self.new_hole()
                # The new clause is reached by exactly the inputs no earlier guard admits; say so in its guard,
                # so that the goal for the new hole carries that knowledge.
                guard_text = ' ∧ '.join('¬(%s)' % Sx.show(g) for g in guards if g is not None)
                self.diag('E-COVER', 'the clauses of `%s` leave some inputs uncovered' % name, last.span,
                          known=self.known(ctxs[0]), counterexample=info,
                          repairs=[{'id': 'r1', 'kind': 'catch_all',
                                    'description': 'add a final clause for the inputs no guard admits: `%s %s | %s ≔ ?%s`.' % (
                                        name, ' '.join(last.params), guard_text, hole),
                                    'after': {'line': last.span.end_line, 'col': last.span.end_col}, 'new_hole': hole,
                                    'function': name, 'params': list(last.params), 'guard': guard_text}])
        self.current = None

    def check_clause(self, fname: str, params: List[Tuple[Optional[str], Sx.Type]], result: Sx.Type,
                     cl: Sx.Clause, earlier: List[Optional[Sx.Expr]]) -> Ctx:
        if len(cl.params) != len(params):
            raise Problem('E-ARITY', '`%s` takes %d parameter(s); this clause names %d' % (fname, len(params), len(cl.params)), cl.span)
        if len(set(cl.params)) != len(cl.params):
            raise Problem('E-DUP', 'a parameter is named twice in this clause', cl.span)
        self.clause_params = list(cl.params)
        types: Dict[str, Sx.Type] = {}
        hyps: List[Sx.Expr] = []
        for i, ((x, tau), p) in enumerate(zip(params, cl.params)):
            for (x2, _), p2 in zip(params[:i], cl.params[:i]):
                if x2 is not None and x2 in Sx.type_vars(tau):
                    tau = Sx.subst_type(tau, x2, named(p2), self.names)
            types[p] = tau
            hyps += self.refine_hyp(tau, p)
        base = Ctx(types, hyps, {})
        if cl.guard is not None:
            self.check(cl.guard, Sx.BOOL, base)
        unguarded_before = any(g is None for g in earlier)
        if unguarded_before:
            self.diag('W-UNREACH', 'an earlier clause of `%s` has no guard, so this clause can never run' % fname, cl.span)
        elif cl.guard is not None:
            before = [neg(g) for g in earlier if g is not None]
            status, info = self.decide(base, neg(conj(before + [cl.guard])))
            if status == 'valid':
                self.diag('W-UNREACH', 'no input reaches this clause of `%s`: its guard excludes everything the earlier clauses left' % fname,
                          cl.guard.span, guard=Sx.show(cl.guard), known=self.known(base))
            else:
                if status == 'invalid':
                    for j, g in enumerate(earlier):
                        if g is None:
                            continue
                        pre = [neg(h) for h in earlier[:j] if h is not None]
                        overlap, _ = self.decide(base, neg(conj(pre + [g, cl.guard])))
                        if overlap == 'invalid':             # some input satisfies both guards
                            self.diag('W-OVERLAP', 'this clause overlaps clause %d of `%s`: inputs satisfying both guards take clause %d, the first match' % (
                                j + 1, fname, j + 1), cl.guard.span, guard=Sx.show(cl.guard), other=Sx.show(g))
                            break
                rest = [h for h in conjuncts(cl.guard)]
                for k, c in enumerate(rest):
                    others = rest[:k] + rest[k + 1:]
                    redundant, _ = self.decide(base.with_hyps(others), c)
                    if redundant == 'valid':
                        self.diag('W-REDUNDANT', 'this conjunct always holds here and can be dropped', getattr(c, 'span', None), conjunct=Sx.show(c))
        expected = result
        for (x, _), p in zip(params, cl.params):
            if x is not None and x in Sx.type_vars(expected):
                expected = Sx.subst_type(expected, x, named(p), self.names)
        body_ctx = base.with_hyps([cl.guard]) if cl.guard is not None else base
        self.check(cl.body, expected, body_ctx)
        return base

    # -- expressions

    def check(self, e: Sx.Expr, tau: Sx.Type, ctx: Ctx) -> None:
        if isinstance(e, Sx.Hole):
            self.add_goal(e, tau, ctx)
            return
        if isinstance(e, Sx.Ann):
            self.check_type_wf(e.type, dict(ctx.types), e.span)
            self.accepts(e.type, tau, ctx, e)
            self.check(e.expr, e.type, ctx)
            return
        if isinstance(e, Sx.If):
            path: List[Sx.Expr] = []
            for cond, body in e.branches:
                self.check(cond, Sx.BOOL, ctx.with_hyps(path))
                self.check(body, tau, ctx.with_hyps(path + [cond]))
                path = path + [neg(cond)]
            self.check(e.else_body, tau, ctx.with_hyps(path))
            return
        if isinstance(e, Sx.Let):
            sigma = self.infer(e.value, ctx)
            types = dict(ctx.types)
            types[e.name] = sigma
            # The binding itself becomes a known fact, so `m ≔ a − 1` lets the kernel reason about m.
            hyps = ctx.hyps + self.refine_hyp(sigma, e.name) + [mk('=', named(e.name), e.value)]
            self.check(e.body, tau, Ctx(types, hyps, dict(ctx.defs) | {e.name: e.value}))
            return
        self.accepts(self.infer(e, ctx), tau, ctx, e)

    def add_goal(self, e: Sx.Hole, tau: Sx.Type, ctx: Ctx) -> None:
        if e.name in self.goal_ids:
            raise Problem('E-DUP', 'the hole `?%s` appears twice; holes need distinct names' % e.name, e.span)
        self.goal_ids.add(e.name)
        self.goals.append(Goal(e.name, e.span, tau, ctx, self.current or ''))

    def accepts(self, sigma: Sx.Type, tau: Sx.Type, ctx: Ctx, e: Sx.Expr, code: str = 'E-RESULT',
                where: str = '', split: Optional[Sx.Span] = None) -> None:
        """A value of type σ is used where type τ is expected."""
        if isinstance(sigma, Sx.TyFun) or isinstance(tau, Sx.TyFun):
            if not (isinstance(sigma, Sx.TyFun) and isinstance(tau, Sx.TyFun)):
                raise Problem('E-TYPE', 'expected %s, found the function type %s' % (Sx.show_type(tau), Sx.show_type(sigma)), e.span)
            if Sx.show_type(sigma) != Sx.show_type(tau):
                raise Problem('E-TYPE', 'function types differ: expected %s, found %s' % (Sx.show_type(tau), Sx.show_type(sigma)), e.span)
            return
        if self.base(sigma) is not self.base(tau):
            raise Problem('E-TYPE', 'expected %s, found %s%s' % (Sx.show_type(tau), Sx.show_type(sigma), where), e.span)
        if not isinstance(tau, Sx.TyRefine):
            return
        # State the obligation about the expression itself, so that a counterexample is
        # given in terms of the program's own variables.
        q = Sx.subst(tau.pred, tau.name, e, self.names)
        p = Sx.subst(sigma.pred, sigma.name, e, self.names) if isinstance(sigma, Sx.TyRefine) else Sx.BoolLit(True, Sx.ZERO_SPAN)
        needed = Sx.show(q)
        message = '`%s`%s must satisfy `%s`, and that does not follow from what is known here.' % (Sx.show(e), where, needed)
        self.obligation(ctx, mk('→', p, q), e.span, code, needed, message, split if split is not None else e.span)

    def infer(self, e: Sx.Expr, ctx: Ctx) -> Sx.Type:
        if isinstance(e, Sx.IntLit):
            return Sx.INT
        if isinstance(e, Sx.BoolLit):
            return Sx.BOOL
        if isinstance(e, Sx.StrLit):
            return Sx.STR
        if isinstance(e, Sx.Var):
            if e.name in ctx.types:
                return ctx.types[e.name]
            if e.name in self.sigs and (e.name in self.defined or e.name == self.current):
                return self.sigs[e.name]
            if e.name in self.sigs:
                raise Problem('E-ORDER', '`%s` is defined later in this file. A definition may only use what comes before it, or itself.' % e.name, e.span)
            raise Problem('E-UNBOUND', 'nothing is named `%s`' % e.name, e.span)
        if isinstance(e, Sx.Un):
            self.check(e.expr, Sx.INT if e.op == '−' else Sx.BOOL, ctx)
            return Sx.INT if e.op == '−' else Sx.BOOL
        if isinstance(e, Sx.Bin):
            return self.infer_bin(e, ctx)
        if isinstance(e, Sx.If):
            return self.infer_if(e, ctx)
        if isinstance(e, Sx.Let):
            sigma = self.infer(e.value, ctx)
            types = dict(ctx.types)
            types[e.name] = sigma
            return self.infer(e.body, Ctx(types, ctx.hyps + self.refine_hyp(sigma, e.name) + [mk('=', named(e.name), e.value)],
                                          dict(ctx.defs) | {e.name: e.value}))
        if isinstance(e, Sx.App):
            return self.infer_app(e, ctx)
        if isinstance(e, Sx.Ann):
            self.check_type_wf(e.type, dict(ctx.types), e.span)
            self.check(e.expr, e.type, ctx)
            return e.type
        if isinstance(e, Sx.Hole):
            raise Problem('E-HOLE', 'the hole `?%s` has no expected type here. Annotate it, for example `(?%s : ℤ)`.' % (e.name, e.name), e.span)
        raise Problem('E-TYPE', 'cannot type this expression', getattr(e, 'span', None))

    def infer_bin(self, e: Sx.Bin, ctx: Ctx) -> Sx.Type:
        op = e.op
        if op in ('+', '−', '·'):
            self.check(e.left, Sx.INT, ctx)
            self.check(e.right, Sx.INT, ctx)
            return Sx.INT
        if op in ('/', 'mod'):
            self.check(e.left, Sx.INT, ctx)
            self.check(e.right, Sx.INT, ctx)
            needed = Sx.show(mk('≠', e.right, Sx.IntLit(0, Sx.ZERO_SPAN)))
            self.obligation(ctx, mk('≠', e.right, Sx.IntLit(0, Sx.ZERO_SPAN)), e.span, 'E-COND', needed,
                            '`%s` needs `%s`, and that does not follow from what is known here.' % (Sx.show(e), needed), e.span)
            return Sx.INT
        if op in CMP_OPS:
            left = self.base(self.infer(e.left, ctx))
            if not isinstance(left, Sx.TyBase):
                raise Problem('E-TYPE', 'functions cannot be compared', e.span)
            self.check(e.right, left, ctx)
            return Sx.BOOL
        self.check(e.left, Sx.BOOL, ctx)
        self.check(e.right, Sx.BOOL, ctx)
        return Sx.BOOL

    def infer_if(self, e: Sx.If, ctx: Ctx) -> Sx.Type:
        path: List[Sx.Expr] = []
        conds: List[Sx.Expr] = []
        tys: List[Sx.Type] = []
        for cond, body in e.branches:
            self.check(cond, Sx.BOOL, ctx.with_hyps(path))
            conds.append(conj(path + [cond]))
            tys.append(self.infer(body, ctx.with_hyps(path + [cond])))
            path = path + [neg(cond)]
        conds.append(conj(path))
        tys.append(self.infer(e.else_body, ctx.with_hyps(path)))
        if all(Sx.show_type(t) == Sx.show_type(tys[0]) for t in tys):
            return tys[0]
        if not all(self.base(t) is Sx.INT for t in tys):
            raise Problem('E-TYPE', 'the branches of this `if` have different types: %s' %
                          ', '.join(Sx.show_type(t) for t in tys), e.span)
        z = Sx.fresh('z', self.names | set(ctx.types))
        parts = []
        for cond, t in zip(conds, tys):
            pred = Sx.subst(t.pred, t.name, named(z), self.names) if isinstance(t, Sx.TyRefine) else Sx.BoolLit(True, Sx.ZERO_SPAN)
            parts.append(mk('→', cond, pred))
        return Sx.TyRefine(z, Sx.INT, conj(parts))

    def infer_app(self, e: Sx.App, ctx: Ctx) -> Sx.Type:
        ft = self.infer(e.head, ctx)
        if not isinstance(ft, Sx.TyFun):
            raise Problem('E-TYPE', 'only functions can be applied', e.span)
        fname = e.head.name if isinstance(e.head, Sx.Var) else 'this function'
        args = list(e.args)
        k = 0
        while isinstance(ft, Sx.TyFun) and args:
            arg = args.pop(0)
            k += 1
            pname = ft.param or (ft.ptype.name if isinstance(ft.ptype, Sx.TyRefine) else None)
            if isinstance(arg, (Sx.Hole, Sx.Ann)):
                # the expected type is known here, so a hole becomes a goal and an annotation is checked against it
                self.check(arg, ft.ptype, ctx)
            else:
                sigma = self.infer(arg, ctx)
                self.accepts(sigma, ft.ptype, ctx, arg, code='E-COND',
                             where=' (to be passed as argument %d of `%s`)' % (k, fname), split=e.span)
            ft = Sx.subst_type(ft.rtype, pname, arg, self.names) if pname is not None and pname in Sx.type_vars(ft.rtype) else ft.rtype
        if args:
            raise Problem('E-ARITY', '`%s` is given %d argument(s) more than it takes' % (fname, len(args)), e.span)
        if isinstance(e.head, Sx.Var) and e.head.name == self.current and self.params:
            self.check_termination(e, ctx)
        return ft

    def check_termination(self, e: Sx.App, ctx: Ctx) -> None:
        # The parameters are those of the clause being checked (each clause names its own).
        pnames = self.clause_params
        if len(e.args) != len(pnames):
            return                                           # the arity mismatch is reported separately
        smaller = lambda i: mk('<', e.args[i], named(pnames[i]))  # noqa: E731
        if self.measure_idx and max(self.measure_idx) < len(pnames):
            # lexicographic: the call is fine if an earlier position is equal and a later one shrinks
            idx = self.measure_idx
            candidates = [conj([mk('=', e.args[j], named(pnames[j])) for j in idx[:t]] + [smaller(i)]) for t, i in enumerate(idx)]
            what = ', then '.join(self.measure_names)
        else:
            candidates = [smaller(i) for i in range(len(pnames))]
            what = 'any parameter'
        # The goal is a disjunction, so one candidate that is proved on its own is enough.  Trying them
        # separately also keeps a candidate the checker cannot express (say, one mentioning a call)
        # from hiding a candidate it can prove.
        verdict, info = 'valid', None
        for candidate in candidates:
            verdict, info = self.decide(ctx, candidate)
            if verdict != 'invalid':
                break
        status = verdict
        if status == 'invalid':
            self.diag('E-TERM', 'this recursive call does not make %s strictly smaller, so `%s` need not terminate.' % (what, self.current),
                      e.span, known=self.known(ctx), counterexample=info,
                      advice='Change the arguments of the call, or add a `decreasing` line naming the parameter that shrinks.')
        elif status == 'unknown':
            self.diag('E-FRAGMENT', 'the checker cannot prove that this recursive call terminates: %s' % info, e.span)


def check_source(src: str) -> Report:
    """Kernel entry point: parse and check a program."""
    try:
        decls = Sx.parse_program(src)
    except (Sx.ParseError, Sx.LexError) as err:
        span = Sx.Span(err.line, err.col, err.line, err.col, 0, 0)          # type: ignore[attr-defined]
        report = Report([], [Diag('E-PARSE', 'the program cannot be read: %s' % err, span)], [], {}, {}, {})
        report.diags[0].symbol = None  # type: ignore[attr-defined]
        return report
    return Checker(decls).run()
