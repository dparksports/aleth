"""Exact decision procedure for quantifier-free linear integer arithmetic with Booleans.

Trusted kernel component.  Every obligation the checker emits ends up here, so the
rest of the system is allowed to be wrong as long as this module's answers are
right.

Fragment
    Boolean connectives   ∧  ∨  ¬  →  ↔
    Linear terms          c,  x,  t + u,  t − u,  c · t          over unbounded integers
    Atoms                 t ≤ u,   t = u,   Boolean variables

Outside the fragment, or beyond a search budget, the module raises ``Unknown``.
It never answers "unsatisfiable" for a formula it cannot decide.

Answers
    satisfiable(f)  →  ('sat', model)  |  ('unsat',)
    valid(hyps, g)  →  ('valid', None)  |  ('invalid', model)  |  raises Unknown

A model is only returned after it has been checked against the input, so a
reported counterexample always really is one.

How it decides
    The Boolean structure is expanded to disjunctive normal form.  Each
    conjunction of atoms is then decided over the integers:

    * an equality with a unit coefficient removes its variable by substitution;
    * an equality without one is rewritten by an integer change of variables
      (two variables are replaced by two new ones through a unimodular map),
      which strictly shrinks its smallest coefficient, so this terminates;
    * inequalities are eliminated pairwise.  A lower bound c·v ≥ L and an upper
      bound d·v ≤ U leave some integer v exactly when the interval
      [d·L, c·U] contains a multiple of c·d: always, if it is at least c·d − 1
      wide, otherwise only for particular residues, which are branched on.
"""
import math
from typing import Dict, List, Optional, Tuple

Poly = Tuple[Dict[str, int], int]            # (coefficients, constant)
Model = Dict[str, object]                     # variable → int or bool
Formula = tuple
Constraint = Tuple[str, Dict[str, int], int]  # ('le' | 'eq', coefficients, constant): Σ c·x + k ≤ 0 | = 0

BUDGET_NODES = 60000
BUDGET_TERMS = 60000
BUDGET_CONSTRAINTS = 5000

ATOMS = ('le', 'eq', 'ne', 'bool', 'nbool')


class Unknown(Exception):
    """The formula is outside the fragment or the search budget ran out."""


# ----------------------------------------------------------------- polynomials

def P(const: int = 0, coefs: Optional[Dict[str, int]] = None) -> Poly:
    return ({v: c for v, c in (coefs or {}).items() if c}, const)


def p_add(a: Poly, b: Poly) -> Poly:
    co = dict(a[0])
    for v, c in b[0].items():
        n = co.get(v, 0) + c
        if n:
            co[v] = n
        else:
            co.pop(v, None)
    return (co, a[1] + b[1])


def p_neg(a: Poly) -> Poly:
    return ({v: -c for v, c in a[0].items()}, -a[1])


def p_sub(a: Poly, b: Poly) -> Poly:
    return p_add(a, p_neg(b))


def p_scale(a: Poly, k: int) -> Poly:
    if k == 0:
        return ({}, 0)
    return ({v: c * k for v, c in a[0].items()}, a[1] * k)


def p_eval(a: Poly, env: Model) -> int:
    return a[1] + sum(c * env[v] for v, c in a[0].items())


def p_show(a: Poly) -> str:
    """Readable form of a polynomial, for the built-in calculator."""
    parts = []
    for v, c in sorted(a[0].items()):
        if c == 1:
            parts.append('+ ' + v)
        elif c == -1:
            parts.append('− ' + v)
        else:
            parts.append(('+ ' if c > 0 else '− ') + f'{abs(c)}·{v}')
    if a[1] or not parts:
        parts.append(('+ ' if a[1] >= 0 or not parts else '− ') + str(abs(a[1])))
    return ' '.join(parts).lstrip('+ ')


# ------------------------------------------------------------------- formulas

TRUE: Formula = ('and', [])
FALSE: Formula = ('or', [])


def le(a: Poly, b: Poly) -> Formula:
    return ('le', a, b)


def eq(a: Poly, b: Poly) -> Formula:
    return ('eq', a, b)


def bv(name: str) -> Formula:
    return ('bool', name)


def and_all(fs: List[Formula]) -> Formula:
    out: List[Formula] = []
    for f in fs:
        if f[0] == 'and':
            out.extend(f[1])
        else:
            out.append(f)
    return ('and', out)


def or_all(fs: List[Formula]) -> Formula:
    out: List[Formula] = []
    for f in fs:
        if f[0] == 'or':
            out.extend(f[1])
        else:
            out.append(f)
    return ('or', out)


def NOT(f: Formula) -> Formula:
    return ('not', f)


def IMPLIES(a: Formula, b: Formula) -> Formula:
    return ('or', [('not', a), b])


def IFF(a: Formula, b: Formula) -> Formula:
    return ('or', [('and', [a, b]), ('and', [('not', a), ('not', b)])])


def holds(f: Formula, env: Model) -> bool:
    """Evaluate a formula under an assignment (used to verify models and in tests)."""
    op = f[0]
    if op == 'and':
        return all(holds(x, env) for x in f[1])
    if op == 'or':
        return any(holds(x, env) for x in f[1])
    if op == 'not':
        return not holds(f[1], env)
    if op == 'le':
        return p_eval(f[1], env) <= p_eval(f[2], env)
    if op == 'eq':
        return p_eval(f[1], env) == p_eval(f[2], env)
    if op == 'ne':
        return p_eval(f[1], env) != p_eval(f[2], env)
    if op == 'bool':
        return env[f[1]] is True
    if op == 'nbool':
        return env[f[1]] is False
    raise Unknown('not a Boolean formula: %r' % (op,))


# -------------------------------------------------- negation normal form, DNF

def neg(f: Formula) -> Formula:
    """Negation of an NNF formula, again in NNF.  Integer arithmetic makes ¬(a ≤ b) ≡ b + 1 ≤ a."""
    op = f[0]
    if op == 'not':
        return nnf(f[1])
    if op == 'and':
        return ('or', [neg(x) for x in f[1]])
    if op == 'or':
        return ('and', [neg(x) for x in f[1]])
    if op == 'le':
        return ('le', p_add(f[2], P(1)), f[1])
    if op == 'eq':
        return ('ne', f[1], f[2])
    if op == 'ne':
        return ('eq', f[1], f[2])
    if op == 'bool':
        return ('nbool', f[1])
    if op == 'nbool':
        return ('bool', f[1])
    raise Unknown('not a Boolean formula: %r' % (op,))


def nnf(f: Formula) -> Formula:
    op = f[0]
    if op == 'and':
        return ('and', [nnf(x) for x in f[1]])
    if op == 'or':
        return ('or', [nnf(x) for x in f[1]])
    if op == 'not':
        return neg(nnf(f[1]))
    return f


def _consistent(lits: List[Formula]) -> bool:
    seen = set()
    for l in lits:
        if l[0] == 'bool':
            if ('n', l[1]) in seen:
                return False
            seen.add(('b', l[1]))
        elif l[0] == 'nbool':
            if ('b', l[1]) in seen:
                return False
            seen.add(('n', l[1]))
    return True


def dnf(f: Formula, size: List[int]) -> List[List[Formula]]:
    """Disjunctive normal form as a list of consistent conjunctions of literals."""
    op = f[0]
    if op in ATOMS:
        return [[f]]
    if op == 'and':
        acc: List[List[Formula]] = [[]]
        for x in f[1]:
            dx = dnf(x, size)
            out = []
            for c in acc:
                for d in dx:
                    lits = c + [l for l in d if l not in c]
                    if _consistent(lits):
                        out.append(lits)
            acc = out
            size[0] += len(acc)
            if size[0] > BUDGET_TERMS:
                raise Unknown('budget')
            if not acc:
                return []
        return acc
    if op == 'or':
        out = []
        for x in f[1]:
            out.extend(dnf(x, size))
            size[0] += len(out)
            if size[0] > BUDGET_TERMS:
                raise Unknown('budget')
        return out
    raise Unknown('not in normal form: %r' % (op,))


# ------------------------------------------------------------ integer solving

class _Budget:
    def __init__(self) -> None:
        self.n = 0

    def tick(self) -> None:
        self.n += 1
        if self.n > BUDGET_NODES:
            raise Unknown('budget')


_fresh = [0]


def _new() -> str:
    _fresh[0] += 1
    return '$%d' % _fresh[0]


def _bezout(a: int, b: int) -> Tuple[int, int]:
    """(x, y) with a·x + b·y = 1, for non-zero coprime integers."""
    def egcd(x: int, y: int) -> Tuple[int, int, int]:
        if y == 0:
            return (x, 1, 0)
        g, p, q = egcd(y, x % y)
        return (g, q, p - (x // y) * q)
    _, x, y = egcd(abs(a), abs(b))
    return (x if a > 0 else -x, y if b > 0 else -y)


def _normalize(cs: List[Constraint]) -> Optional[List[Constraint]]:
    """Drop tautologies, divide each constraint by the gcd of its coefficients, detect trivial contradictions."""
    out: List[Constraint] = []
    seen = set()
    for kind, co, c in cs:
        co = {v: a for v, a in co.items() if a}
        if not co:
            if (kind == 'le' and c > 0) or (kind == 'eq' and c != 0):
                return None
            continue
        g = 0
        for a in co.values():
            g = math.gcd(g, abs(a))
            if g == 1:
                break
        if g > 1:
            if kind == 'eq':
                if c % g:
                    return None
                c //= g
            else:
                c = -((-c) // g)          # ceil(c / g)
            co = {v: a // g for v, a in co.items()}
        key = (kind, tuple(sorted(co.items())), c)
        if key in seen:
            continue
        seen.add(key)
        out.append((kind, co, c))
    return out


def _subst(cs: List[Constraint], v: str, ec: Dict[str, int], ek: int) -> List[Constraint]:
    """Replace variable v by Σ ec·x + ek in every constraint."""
    out = []
    for kind, co, c in cs:
        a = co.get(v, 0)
        if a == 0:
            out.append((kind, co, c))
            continue
        co2 = {w: b for w, b in co.items() if w != v}
        for w, b in ec.items():
            n = co2.get(w, 0) + a * b
            if n:
                co2[w] = n
            else:
                co2.pop(w, None)
        out.append((kind, co2, c + a * ek))
    return out


def _search(cs: List[Constraint], ne: List[Tuple[Poly, Poly]], budget: _Budget) -> Optional[list]:
    """Satisfying elimination trail, or None for unsatisfiable."""
    budget.tick()
    cs = _normalize(cs)
    if cs is None:
        return None
    if ne:
        a, b = ne[0]
        d = p_sub(a, b)                       # a ≤ b − 1
        t = _search(cs + [('le', d[0], d[1] + 1)], ne[1:], budget)
        if t is not None:
            return t
        e = p_sub(b, a)                       # b ≤ a − 1
        return _search(cs + [('le', e[0], e[1] + 1)], ne[1:], budget)
    return _eliminate(cs, budget)


def _eliminate(cs: List[Constraint], budget: _Budget) -> Optional[list]:
    budget.tick()
    cs = _normalize(cs)
    if cs is None:
        return None
    if not cs:
        return []
    if len(cs) > BUDGET_CONSTRAINTS:
        raise Unknown('budget')
    eq = next((c for c in cs if c[0] == 'eq'), None)
    if eq is not None:
        return _eliminate_equality(cs, eq, budget)
    return _eliminate_bounds(cs, budget)


def _eliminate_equality(cs: List[Constraint], eq: Constraint, budget: _Budget) -> Optional[list]:
    _, co, c = eq
    rest = [x for x in cs if x is not eq]
    if len(co) == 1:
        (v, a), = co.items()
        if c % a:
            return None
        val = -c // a
        t = _eliminate(_subst(rest, v, {}, val), budget)
        return None if t is None else t + [('sub', v, {}, val)]
    v, a = min(co.items(), key=lambda kv: (abs(kv[1]), kv[0]))
    if abs(a) == 1:
        # a·v + rest + c = 0   with a = ±1   gives   v = −a·(rest + c)
        ec = {w: -a * b for w, b in co.items() if w != v}
        ek = -a * c
        t = _eliminate(_subst(rest, v, ec, ek), budget)
        return None if t is None else t + [('sub', v, ec, ek)]
    # No unit coefficient.  After normalisation the coefficients are coprime overall, so some
    # partner w has g = gcd(|a|, |b|) < |a|.  Put (v, w) = (u·m + (b/g)·t,  x·m − (a/g)·t):
    # a·v + b·w = g·m, and the smallest coefficient of the equality drops from |a| to g.
    w, b = min(((w, b) for w, b in co.items() if w != v), key=lambda kv: (math.gcd(abs(a), abs(kv[1])), kv[0]))
    g = math.gcd(abs(a), abs(b))
    ag, bg = a // g, b // g
    u, x = _bezout(ag, bg)
    m, t_ = _new(), _new()
    e1 = {m: u, t_: bg}
    e2 = {m: x, t_: -ag}
    trail = _eliminate(_subst(_subst(cs, v, e1, 0), w, e2, 0), budget)
    return None if trail is None else trail + [('cov', v, e1, w, e2)]


def _eliminate_bounds(cs: List[Constraint], budget: _Budget) -> Optional[list]:
    occ: Dict[str, int] = {}
    for _, co, _ in cs:
        for v in co:
            occ[v] = occ.get(v, 0) + 1
    v = min(occ, key=lambda z: (occ[z], z))
    uppers: List[Tuple[int, Poly]] = []      # a·v ≤ U
    lowers: List[Tuple[int, Poly]] = []      # c·v ≥ L
    others: List[Constraint] = []
    for kind, co, c in cs:
        a = co.get(v, 0)
        if a == 0:
            others.append((kind, co, c))
            continue
        rest = {w: b for w, b in co.items() if w != v}
        if a > 0:
            uppers.append((a, p_neg((rest, c))))
        else:
            lowers.append((-a, (rest, c)))
    pairs = [(c, L, d, U) for (c, L) in lowers for (d, U) in uppers]

    def rec(i: int, acc: List[Constraint]) -> Optional[list]:
        budget.tick()
        if i == len(pairs):
            t = _eliminate(others + acc, budget)
            return None if t is None else t + [('bounds', v, uppers, lowers)]
        c, L, d, U = pairs[i]
        D = c * d
        A = p_scale(L, d)
        B = p_scale(U, c)
        gap = p_sub(A, B)
        # wide enough to always contain a multiple of D:   B − A ≥ D − 1
        t = rec(i + 1, acc + [('le', gap[0], gap[1] + D - 1)])
        if t is not None:
            return t
        # otherwise the multiple must be A + k for one of few k, and it must not exceed B
        for k in range(D - 1):
            m = _new()
            co = dict(A[0])
            co[m] = co.get(m, 0) - D
            t = rec(i + 1, acc + [('eq', co, A[1] + k), ('le', gap[0], gap[1] + k)])
            if t is not None:
                return t
        return None

    return rec(0, [])


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


def _pe(a: Poly, env: Model) -> int:
    """Evaluate a polynomial, treating not-yet-assigned variables as 0."""
    return a[1] + sum(c * env.get(v, 0) for v, c in a[0].items())


def _choose(v: str, uppers: List[Tuple[int, Poly]], lowers: List[Tuple[int, Poly]], env: Model) -> int:
    """Smallest integer satisfying every recorded bound on v, given the other variables."""
    lo = None
    hi = None
    for c, L in lowers:
        q = _ceil_div(_pe(L, env), c)
        lo = q if lo is None else max(lo, q)
    for a, U in uppers:
        q = _pe(U, env) // a
        hi = q if hi is None else min(hi, q)
    if lo is None and hi is None:
        return 0
    if lo is None:
        assert hi is not None
        return hi
    if hi is None:
        return lo
    if lo > hi:
        raise Unknown('internal: empty interval')
    return lo


def _reconstruct(trail: list) -> Model:
    """Turn an elimination trail into an assignment.

    The trail is in elimination order: the first entry is the variable removed last.
    Each entry only mentions variables that were still present when it was created,
    so walking forward always finds the values it needs.
    """
    env: Model = {}
    for entry in trail:
        kind = entry[0]
        if kind == 'sub':
            _, v, ec, ek = entry
            env[v] = ek + sum(b * env.get(w, 0) for w, b in ec.items())
        elif kind == 'cov':
            _, v, e1, w, e2 = entry
            env[v] = sum(b * env.get(z, 0) for z, b in e1.items())
            env[w] = sum(b * env.get(z, 0) for z, b in e2.items())
        else:
            _, v, uppers, lowers = entry
            env[v] = _choose(v, uppers, lowers, env)
    return env


def _lit_holds(l: Formula, env: Model) -> bool:
    if l[0] == 'bool':
        return env.get(l[1]) is True
    if l[0] == 'nbool':
        return env.get(l[1]) is False
    if l[0] == 'ne':
        return p_eval(l[1], env) != p_eval(l[2], env)
    return holds(l, env)


def _theory(lits: List[Formula], budget: _Budget) -> Optional[Model]:
    # Every variable starts at 0: variables that no constraint ends up restricting keep that value.
    env: Model = {}
    for l in lits:
        if l[0] in ('le', 'eq', 'ne'):
            for name in list(l[1][0]) + list(l[2][0]):
                env[name] = 0
    cs: List[Constraint] = []
    ne: List[Tuple[Poly, Poly]] = []
    for l in lits:
        op = l[0]
        if op == 'bool':
            if env.get(l[1]) is False:
                return None
            env[l[1]] = True
        elif op == 'nbool':
            if env.get(l[1]) is True:
                return None
            env[l[1]] = False
        elif op == 'le':
            d = p_sub(l[1], l[2])
            cs.append(('le', d[0], d[1]))
        elif op == 'eq':
            d = p_sub(l[1], l[2])
            cs.append(('eq', d[0], d[1]))
        else:
            ne.append((l[1], l[2]))
    trail = _search(cs, ne, budget)
    if trail is None:
        return None
    env.update(_reconstruct(trail))
    for l in lits:                       # never hand out a wrong model
        if not _lit_holds(l, env):
            raise Unknown('internal: model failed verification')
    return env


# ------------------------------------------------------------------- entry points

def variables(f: Formula) -> Tuple[List[str], List[str]]:
    """(integer variables, Boolean variables) occurring in a formula."""
    ints, bools = set(), set()

    def poly(a: Poly) -> None:
        ints.update(a[0])

    def go(g: Formula) -> None:
        op = g[0]
        if op in ('and', 'or'):
            for x in g[1]:
                go(x)
        elif op == 'not':
            go(g[1])
        elif op in ('bool', 'nbool'):
            bools.add(g[1])
        elif op in ATOMS:
            poly(g[1])
            poly(g[2])
        else:
            raise Unknown('not a Boolean formula: %r' % (op,))

    go(f)
    return sorted(ints), sorted(bools)


def satisfiable(f: Formula) -> Tuple[str, Optional[Model]]:
    size = [0]
    ints, bools = variables(f)
    for lits in dnf(nnf(f), size):
        model = _theory(lits, _Budget())
        if model is not None:
            # Speak about every variable of the formula, not only those on the satisfying branch.
            full: Model = {name: 0 for name in ints}
            full.update({name: False for name in bools})
            full.update(model)
            return ('sat', full)
    return ('unsat', None)


def valid(hyps: List[Formula], goal: Formula) -> Tuple[str, Optional[Model]]:
    """Decide  (∧ hyps) ⇒ goal.  Raises Unknown when it cannot."""
    status, model = satisfiable(and_all(list(hyps) + [('not', goal)]))
    if status == 'unsat':
        return ('valid', None)
    return ('invalid', model)
