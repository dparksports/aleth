"""Type checker and obligation generator.

Trusted kernel component, together with solve.py.  Everything else in the system
(hole fillers, repair generators, the agent) may propose anything; nothing is
accepted until this module has checked it.

What it guarantees for a program with no errors and no holes
    * every expression is well typed, and every guard is a Boolean condition;
    * the clauses of each function cover every input admitted by its parameters;
    * inside each clause, the parameter refinements and the guard are known;
    * every call receives arguments satisfying the callee's preconditions;
    * every result satisfies the refinement in the signature;
    * every sequence has the length its type states, and every index is in range;
    * every recursive call makes a declared (or some) parameter strictly smaller
      (for a sequence: shorter), so every function terminates;
    * division never divides by zero.

All of that holds for the program as written, taking the contract of each
primitive (`prim`) as given.

How obligations arise
    A refinement type {x : τ | P} is a condition carried by the data.  Whenever a
value of type σ is used where {x : τ | Q} is expected, the kernel asks whether
(what is known about the value) ⇒ Q[x := value].  Path conditions (clause guards,
branches of `if`) are hypotheses.

How conditions are decided
    Logic turns a condition into a solver formula in three layers, each used where
the one before does not reach: exact linear integer arithmetic (solve.py), exact
values of closed terms, and the sign of a term that is neither (Logic's docstring).
A layer that cannot decide something never guesses: the report says so.
"""
import itertools
from fractions import Fraction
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


def flatten(t: Sx.Type) -> Tuple[List[Tuple[Optional[str], Sx.Type]], Sx.Type]:
    """A function type as its parameters and its result."""
    params: List[Tuple[Optional[str], Sx.Type]] = []
    while isinstance(t, Sx.TyFun):
        name = t.param or (t.ptype.name if isinstance(t.ptype, Sx.TyRefine) else None)
        params.append((name, t.ptype))
        t = t.rtype
    return params, t


def length_vars(t: Sx.Type) -> Set[str]:
    """The names that occur in the length of a sequence somewhere in a type."""
    if isinstance(t, Sx.TyVec):
        return set(Sx.free_vars(t.n)) | length_vars(t.elem)
    if isinstance(t, Sx.TyRefine):
        return length_vars(t.base)
    if isinstance(t, Sx.TyFun):
        return length_vars(t.ptype) | length_vars(t.rtype)
    return set()


def dimensions(sig: Sx.Type) -> int:
    """How many of a primitive's leading parameters are dimensions: integers that give a length."""
    t, k = sig, 0
    while isinstance(t, Sx.TyFun):
        name, ptype, rest = t.param or (t.ptype.name if isinstance(t.ptype, Sx.TyRefine) else None), t.ptype, t.rtype
        if name is None or base(ptype) is not Sx.INT or name not in length_vars(rest):
            break
        k += 1
        t = rest
    return k



def given(sig: Sx.Type, nargs: int) -> int:
    """How many of a primitive's leading dimensions a call leaves out."""
    return dimensions(sig) if isinstance(sig, Sx.TyFun) and nargs == len(flatten(sig)[0]) - dimensions(sig) else 0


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


class NotGround(Exception):
    """A term has no closed value: a variable without a value, a call, a hole."""


def base(t: Sx.Type) -> Sx.Type:
    """The type underneath its refinements."""
    while isinstance(t, Sx.TyRefine):
        t = t.base
    return t


def is_zero(e: Sx.Expr) -> bool:
    return (isinstance(e, Sx.IntLit) and e.n == 0) or (isinstance(e, Sx.RealLit) and e.value == 0)


def int_literal(e: Sx.Expr) -> Optional[int]:
    """The value of an integer written as a literal (`3`, `−1`), or None."""
    if isinstance(e, Sx.IntLit):
        return e.n
    if isinstance(e, Sx.Un) and e.op == '−' and isinstance(e.expr, Sx.IntLit):
        return -e.expr.n
    return None


def plain(v: object) -> object:
    """An exact number as a report can show it: an int when it is one."""
    return int(v) if isinstance(v, Fraction) and v.denominator == 1 else v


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


def holds(op: str, a: object, b: object) -> bool:
    """The comparison of two exact values."""
    if op == '=':
        return a == b
    if op == '≠':
        return a != b
    if op == '<':
        return a < b
    if op == '≤':
        return a <= b
    if op == '>':
        return a > b
    return a >= b


# The sign of a sum, difference, product or quotient of two terms of known sign, over an
# ordered field (ℝ; sums, differences and products also over ℤ).  P positive, N negative,
# Z zero.  A pair missing from the table is not determined by the signs of the parts.
LETTERS = 'PNZ'
SWAP = {'P': 'N', 'N': 'P', 'Z': 'Z'}
MIRROR = {'>': '<', '<': '>', '≥': '≤', '≤': '≥', '=': '=', '≠': '≠'}
ZERO_LETTER = {'>': ('P', True), '≥': ('N', False), '<': ('N', True), '≤': ('P', False), '=': ('Z', True), '≠': ('Z', False)}
_SIGN = {
    '+': {('P', 'P'): 'P', ('P', 'Z'): 'P', ('Z', 'P'): 'P', ('N', 'N'): 'N', ('N', 'Z'): 'N', ('Z', 'N'): 'N', ('Z', 'Z'): 'Z'},
    '−': {('P', 'N'): 'P', ('P', 'Z'): 'P', ('N', 'P'): 'N', ('N', 'Z'): 'N', ('Z', 'P'): 'N', ('Z', 'N'): 'P', ('Z', 'Z'): 'Z'},
    '·': {('P', 'P'): 'P', ('P', 'N'): 'N', ('N', 'P'): 'N', ('N', 'N'): 'P',
          ('P', 'Z'): 'Z', ('Z', 'P'): 'Z', ('N', 'Z'): 'Z', ('Z', 'N'): 'Z', ('Z', 'Z'): 'Z'},
    '/': {('P', 'P'): 'P', ('P', 'N'): 'N', ('N', 'P'): 'N', ('N', 'N'): 'P', ('Z', 'P'): 'Z', ('Z', 'N'): 'Z'},
}

# Forms: sequence operations written like function calls, whose rules the kernel applies itself
# because a signature cannot state them ("f's precondition holds for every element").
FORMS = ('map', 'zipWith', 'fold', 'tabulate', 'slice', 'concat')
FORM_ARITY = {'map': 2, 'zipWith': 3, 'fold': 3, 'tabulate': 2, 'slice': 3, 'concat': 2}
FORM_USE = {'map': 'map f v', 'zipWith': 'zipWith f u v', 'fold': 'fold f e v',
            'tabulate': 'tabulate n f', 'slice': 'slice v lo hi', 'concat': 'concat u v'}


class Sign:
    """The sign of a term.

    `key` names the term for the closure of sign facts (None when it has none).  `f` gives, for each
    letter, the solver formula saying the term has it.  Facts are recorded by key in the key's own
    letters; `swap` says this term's letters are the key's exchanged.
    """
    __slots__ = ('key', 'swap', 'f')

    def __init__(self, key: Optional[str], swap: bool, f: Dict[str, S.Formula]) -> None:
        self.key, self.swap, self.f = key, swap, f


class Logic:
    """Turns surface terms into solver formulas.

    Three layers, each used where the one before does not reach:

    1. Linear integer arithmetic, exactly, as polynomials.  A quotient or remainder by a *constant*
       stays inside through auxiliary variables tied to the dividend by side constraints
       (a = c·q + r with 0 ≤ r < |c|).  A call with an integer result is a fixed unknown value:
       functions are total and have no effects, so the same call always denotes the same number,
       which is what lets a function's declared result condition be used at a call site.
    2. Closed terms (constants inlined, no variable left) by their exact values.
    3. Everything else through its *sign*.  A term that is not linear gets three atoms, positive,
       negative and zero.  The solver itself is given only atoms and the sign facts that are outright
       stated or derived; it is never given the rules, which its case enumeration could not afford.
       The rules are applied by `close`, a closure over (term, letter) facts that adds only what an
       ordered field guarantees (`_SIGN`), and `Checker.decide` splits on the sign of the variables
       still unknown.  So this layer can fail to prove something, never prove what is false; and an
       example of failure drawn from it is kept only after `Checker.breaks` has checked it by exact
       evaluation.
    """

    def __init__(self, consts: Dict[str, Sx.Expr], avoid: Set[str], shadow: Set[str],
                 types: Dict[str, Sx.Type], sigs: Dict[str, Sx.Type]) -> None:
        # `shadow` holds the names of locals in scope: a local named like a constant hides the constant.
        self.consts, self.avoid, self.shadow, self.types, self.sigs = consts, avoid, shadow, types, sigs
        self.extra: List[S.Formula] = []
        self.aux: Dict[Tuple[str, int], Tuple[str, str]] = {}
        self.opaque: Dict[str, str] = {}
        self.terms: Dict[str, Optional[tuple]] = {}       # key -> how the term's sign follows from its parts
        self.signs: Dict[str, Sign] = {}                  # key -> its atoms, in the key's own letters
        self.bvars: Dict[Tuple[str, str], str] = {}       # (key, letter) -> Boolean solver variable
        self.exprs: Dict[str, Sx.Expr] = {}                # key -> the term, for the keys that are one term
        self.approx = False
        self.changed = False
        self.count = 0

    def opaque_var(self, e: Sx.Expr) -> str:
        if any(isinstance(x, Sx.Hole) for x in Sx.walk(e)):
            raise NotLogic('the condition mentions a hole that is not filled yet', hole=True)
        key = Sx.show(e)
        if key not in self.opaque:
            self.count += 1
            self.opaque[key] = '$u%d' % self.count
        return self.opaque[key]

    # -- what sort of value a term is

    @staticmethod
    def _b(t: Optional[Sx.Type]) -> Optional[Sx.Type]:
        """A type estimate without its refinements; None for a function or for nothing known."""
        if t is None or isinstance(t, Sx.TyFun):
            return None
        return base(t)

    def sort_of(self, e: Sx.Expr) -> Optional[Sx.Type]:
        """A quiet estimate of the type of `e`: a base type, a Vec type, a function type, or None
        when that is not known.  It never raises: it only decides which layer above is used."""
        if isinstance(e, Sx.IntLit):
            return Sx.INT
        if isinstance(e, Sx.RealLit):
            return Sx.REAL
        if isinstance(e, Sx.BoolLit):
            return Sx.BOOL
        if isinstance(e, Sx.StrLit):
            return Sx.STR
        if isinstance(e, Sx.Var):
            if e.name in self.types:
                return self.types[e.name]
            if e.name in self.consts and e.name not in self.shadow:
                return self.sort_of(self.consts[e.name])
            return self.sigs.get(e.name)
        if isinstance(e, Sx.Ann):
            return e.type
        if isinstance(e, Sx.Un):
            if e.op == '#':
                return Sx.INT
            return self.sort_of(e.expr) if e.op == '−' else Sx.BOOL
        if isinstance(e, Sx.Bin):
            if e.op in CMP_OPS or e.op in BOOL_OPS:
                return Sx.BOOL
            if e.op == 'mod':
                return Sx.INT
            left, right = self._b(self.sort_of(e.left)), self._b(self.sort_of(e.right))
            if isinstance(left, Sx.TyBase) and (right is None or isinstance(right, Sx.TyBase)):
                if left is Sx.INT and right is Sx.REAL and int_literal(e.left) is not None:
                    return Sx.REAL                                 # 2·x is real when x is
                return left
            return right
        if isinstance(e, Sx.VecLit):
            first = self._b(self.sort_of(e.elems[0])) if e.elems else None
            return Sx.TyVec(Sx.IntLit(len(e.elems), Sx.ZERO_SPAN), first if first is not None else Sx.REAL)
        if isinstance(e, Sx.Index):
            v = self._b(self.sort_of(e.vec))
            return v.elem if isinstance(v, Sx.TyVec) else None
        if isinstance(e, Sx.If):
            for _, body in e.branches:
                t = self.sort_of(body)
                if t is not None:
                    return t
            return self.sort_of(e.else_body)
        if isinstance(e, Sx.Let):
            return self.sort_of(e.body)
        if isinstance(e, Sx.App):
            if not isinstance(e.head, Sx.Var):
                return None
            name = e.head.name
            if name in self.types or (name in self.consts and name not in self.shadow):
                return None                                # a local shadows a function of the same name
            if name in FORMS:
                return self.form_shape(e)
            t = self.sigs.get(name)
            if t is None:
                return None
            for _ in range(given(t, len(e.args))):
                t = t.rtype
            for arg in e.args:
                if not isinstance(t, Sx.TyFun):
                    return None
                pname = t.param or (t.ptype.name if isinstance(t.ptype, Sx.TyRefine) else None)
                if pname is not None and pname in Sx.type_vars(t.rtype):
                    t = Sx.subst_type(t.rtype, pname, arg, self.avoid)
                else:
                    t = t.rtype
            return None if isinstance(t, Sx.TyFun) else t
        return None

    def is_real(self, e: Sx.Expr) -> bool:
        return self._b(self.sort_of(e)) is Sx.REAL

    def vec_of(self, e: Sx.Expr) -> Optional[Sx.TyVec]:
        v = self._b(self.sort_of(e))
        return v if isinstance(v, Sx.TyVec) else None

    def result_of(self, f: Sx.Expr, k: int) -> Optional[Sx.Type]:
        """The result type of a named function applied to k explicit arguments, or None."""
        if not isinstance(f, Sx.Var):
            return None
        t = self.sigs.get(f.name)
        if t is None:
            return None
        for _ in range(given(t, k) + k):
            if not isinstance(t, Sx.TyFun):
                return None
            t = t.rtype
        return None if isinstance(t, Sx.TyFun) else t

    def form_shape(self, e: Sx.App) -> Optional[Sx.Type]:
        """The type a form gives its result (the same `Checker.infer_form` computes)."""
        name, a = e.head.name, e.args
        if len(a) != FORM_ARITY[name]:
            return None
        if name in ('map', 'zipWith', 'fold'):
            rho = self.result_of(a[0], 2 if name == 'zipWith' else 1)
            if rho is None:
                return None
            if name == 'fold':
                return self._b(rho)
            v = a[2] if name == 'zipWith' else a[1]
            shape = self.vec_of(v)
            return Sx.TyVec(shape.n, rho) if shape is not None else None
        if name == 'tabulate':
            rho = self.result_of(a[1], 1)
            return Sx.TyVec(a[0], rho) if rho is not None else None
        if name == 'slice':
            shape = self.vec_of(a[0])
            if shape is None:
                return None
            return Sx.TyVec(a[2] if is_zero(a[1]) else Sx.Bin('−', a[2], a[1], Sx.ZERO_SPAN), shape.elem)
        u, v = self.vec_of(a[0]), self.vec_of(a[1])
        if u is None or v is None:
            return None
        return Sx.TyVec(Sx.Bin('+', u.n, v.n, Sx.ZERO_SPAN), u.elem)

    # -- layer 1: polynomials

    def poly(self, e: Sx.Expr) -> S.Poly:
        t = self._b(self.sort_of(e))
        if t is not None and t is not Sx.INT:
            raise NotLogic('`%s` is not an integer term' % Sx.show(e))
        if isinstance(e, Sx.IntLit):
            return S.P(e.n)
        if isinstance(e, Sx.RealLit):
            raise NotLogic('a real number is not an integer term')
        if isinstance(e, Sx.Var):
            if e.name in self.consts and e.name not in self.shadow:
                return self.poly(self.consts[e.name])
            return S.P(0, {e.name: 1})
        if isinstance(e, Sx.Un) and e.op == '−':
            return S.p_neg(self.poly(e.expr))
        if isinstance(e, Sx.Un) and e.op == '#':
            return self.length(e.expr)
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
                base_poly = self.poly(e.left)
                key = (Sx.show(e.left), k)
                if key not in self.aux:
                    self.count += 1
                    self.aux[key] = ('$q%d' % self.count, '$r%d' % self.count)
                    q, r = self.aux[key]
                    self.extra.append(S.eq(base_poly, S.P(0, {q: k, r: 1})))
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

    def length(self, e: Sx.Expr) -> S.Poly:
        """`#e` as a polynomial: a literal's count, or else the length in the type of `e`."""
        if isinstance(e, Sx.VecLit):
            return S.P(len(e.elems))
        shape = self.vec_of(e)
        if shape is not None and not any(isinstance(x, Sx.Hole) for x in Sx.walk(shape.n)):
            return self.poly(shape.n)
        return S.P(0, {self.opaque_var(Sx.Un('#', e, Sx.ZERO_SPAN)): 1})

    # -- layer 2: closed terms

    def value(self, e: Sx.Expr, env: Dict[str, object], mode: str = 'x', free: Optional[Dict[str, float]] = None) -> object:
        """The value of a term once its variables have values: exact (`mode` 'x', rationals) or in
        float64 (`mode` 'f').  `free` gives values to elements of input sequences, which are free.
        Raises NotGround for anything that has no such value here."""
        F = Fraction if mode == 'x' else float
        if free and isinstance(e, Sx.Index):
            text = Sx.show(e)
            if text in free:
                return F(free[text])
        if isinstance(e, Sx.IntLit):
            return F(e.n)
        if isinstance(e, Sx.RealLit):
            return F(e.text)
        if isinstance(e, Sx.BoolLit):
            return e.b
        if isinstance(e, Sx.Var):
            if e.name in env:
                v = env[e.name]
                return v if isinstance(v, (bool, list)) else F(v)
            if e.name in self.consts and e.name not in self.shadow:
                return self.value(self.consts[e.name], env, mode, free)
            raise NotGround(e)
        if isinstance(e, Sx.Ann):
            return self.value(e.expr, env, mode, free)
        if isinstance(e, Sx.Un):
            v = self.value(e.expr, env, mode, free)
            if e.op == '¬':
                return not v
            if e.op == '#':
                return F(len(v))
            return -v
        if isinstance(e, Sx.Bin):
            l, r = self.value(e.left, env, mode, free), self.value(e.right, env, mode, free)
            op = e.op
            if op == '+':
                return l + r
            if op == '−':
                return l - r
            if op == '·':
                return l * r
            if op in ('/', 'mod'):
                if r == 0:
                    raise NotGround(e)
                if op == 'mod' or self.is_integer_division(e):
                    # integers: Euclidean, remainder never negative
                    a, b = int(l), int(r)
                    return a % abs(b) if op == 'mod' else (a - a % abs(b)) // b
                return l / r
            if op in CMP_OPS:
                return holds(op, l, r)
            if op == '∧':
                return bool(l) and bool(r)
            if op == '∨':
                return bool(l) or bool(r)
            if op == '→':
                return (not l) or bool(r)
            return bool(l) == bool(r)                       # ↔
        if isinstance(e, Sx.If):
            for cond, body in e.branches:
                if self.value(cond, env, mode, free):
                    return self.value(body, env, mode, free)
            return self.value(e.else_body, env, mode, free)
        if isinstance(e, Sx.Let):
            return self.value(e.body, dict(env, **{e.name: self.value(e.value, env, mode, free)}), mode, free)
        if isinstance(e, Sx.VecLit):
            return [self.value(x, env, mode, free) for x in e.elems]
        if isinstance(e, Sx.Index):
            v, i = self.value(e.vec, env, mode, free), self.value(e.idx, env, mode, free)
            if isinstance(v, list) and not isinstance(i, bool) and int(i) == i and 0 <= i < len(v):
                return v[int(i)]
            raise NotGround(e)
        raise NotGround(e)

    def is_integer_division(self, e: Sx.Bin) -> bool:
        """Whether `a / b` divides integers or real numbers, by the sorts of its sides (never by their
        values: `2.0 / 4.0` is real division).  A side of unknown sort counts as real when it holds a
        real literal."""
        for side in (e.left, e.right):
            if any(isinstance(x, Sx.RealLit) for x in Sx.walk(side)):
                return False
        sorts = [self._b(self.sort_of(x)) for x in (e.left, e.right)]
        return all(t is Sx.INT for t in sorts)

    # -- layer 3: signs

    def bv(self, key: str, letter: str) -> S.Formula:
        if (key, letter) not in self.bvars:
            self.count += 1
            self.bvars[(key, letter)] = '$s%d' % self.count
        self.approx = True
        return S.bv(self.bvars[(key, letter)])

    def atom_sign(self, key: str) -> Sign:
        if key not in self.signs:
            self.signs[key] = Sign(key, False, {L: self.bv(key, L) for L in LETTERS})
            self.terms.setdefault(key, None)
        return self.signs[key]

    def stated(self, facts: Dict[Tuple[str, str], bool]) -> List[S.Formula]:
        """Sign facts as formulas for the solver.  A constant's facts are left out: it has no atoms."""
        out = []
        for (key, letter), value in facts.items():
            if key in self.signs:
                f = self.signs[key].f[letter]
                out.append(f if value else S.NOT(f))
        return out

    def term_of(self, e: Sx.Expr) -> str:
        """The key of a term that is not a sum: an atom, or a node whose sign follows from its parts."""
        if isinstance(e, Sx.Ann):
            return self.term_of(e.expr)
        if isinstance(e, Sx.Let):
            return self.term_of(Sx.subst(e.body, e.name, e.value, self.avoid))
        key = 'a:' + Sx.show(e)
        if key in self.terms:
            return key
        self.exprs[key] = e
        if isinstance(e, Sx.Bin) and e.op in ('·', '+', '−'):
            self.terms[key] = ('table', e.op, self.term_of(e.left), self.term_of(e.right))
        elif isinstance(e, Sx.Bin) and e.op == '/':
            # quotient: a field quotient only for real numbers (an integer quotient has other sign laws)
            self.terms[key] = ('table', '/', self.term_of(e.left), self.term_of(e.right)) if self.is_real(e) else None
        elif isinstance(e, Sx.Bin) and e.op == 'mod':
            self.terms[key] = ('mod', self.term_of(e.left), self.term_of(e.right))
        elif isinstance(e, Sx.Un) and e.op == '−':
            self.terms[key] = ('neg', self.term_of(e.expr))
        else:
            self.terms[key] = None
        self.atom_sign(key)
        return key

    def linear(self, e: Sx.Expr) -> Optional[Tuple[Fraction, Dict[str, Tuple[Fraction, Sx.Expr]]]]:
        """A term as `constant + Σ coefficient·atom` (coefficients rational), or None when it is not one.
        An atom is any part that is not a sum, a difference, or a multiple: a variable, a call, a product
        of two varying terms.  Sums that simplify to the same thing get the same key, which is what lets
        the checker see that `(x + e) − x` is `e`."""
        if isinstance(e, Sx.Hole):
            raise NotLogic('the condition mentions a hole that is not filled yet', hole=True)
        if isinstance(e, (Sx.IntLit, Sx.RealLit)):
            try:
                return self.value(e, {}), {}
            except NotGround:
                return None
        if isinstance(e, Sx.Ann):
            return self.linear(e.expr)
        if isinstance(e, Sx.Let):
            return self.linear(Sx.subst(e.body, e.name, e.value, self.avoid))
        if isinstance(e, Sx.Un) and e.op == '−':
            f = self.linear(e.expr)
            return None if f is None else (-f[0], {n: (-c, x) for n, (c, x) in f[1].items()})
        if isinstance(e, Sx.Bin) and e.op in ('+', '−', '·', '/'):
            a = self.linear(e.left)
            if a is None:
                return None
            if e.op in ('·', '/'):
                try:
                    c, a = self.value(e.right, {}), a               # x · c   and   x / c
                except NotGround:
                    c = None
                if not isinstance(c, Fraction):
                    try:
                        c, a = self.value(e.left, {}), self.linear(e.right)   # c · x
                    except NotGround:
                        c, a = None, None
                if not isinstance(c, Fraction) or not isinstance(a, tuple):
                    # no constant factor: the whole product or quotient is one atom, with its own sign rules
                    return (Fraction(0), {self.term_of(e): (Fraction(1), e)})
                if c == 0:
                    return (Fraction(0), {}) if e.op == '·' else None
                k = c if e.op == '·' else 1 / c
                return (a[0] * k, {n: (co * k, x) for n, (co, x) in a[1].items()})
            b = self.linear(e.right)
            if b is None:
                return None
            sign = 1 if e.op == '+' else -1
            out = dict(a[1])
            for n, (co, x) in b[1].items():
                total = out[n][0] + sign * co if n in out else sign * co
                if total:
                    out[n] = (total, x)
                else:
                    out.pop(n, None)
            return (a[0] + sign * b[0], out)
        if isinstance(e, (Sx.BoolLit, Sx.StrLit)):
            return None
        key = self.term_of(e)
        self.exprs[key] = e
        return (Fraction(0), {key: (Fraction(1), e)})

    def text_of(self, key: str) -> str:
        return Sx.show(self.exprs[key]) if key in self.exprs else key

    def free_elements(self, types: Dict[str, Sx.Type], bound: Set[str]) -> List[str]:
        """Keys of the elements of input sequences: their values are the program's input, nothing more.
        An element of a sequence that a `let` bound is left out: its value follows from the binding."""
        out = []
        for key, e in self.exprs.items():
            root = e
            while isinstance(root, Sx.Index):
                root = root.vec
            if isinstance(e, Sx.Index) and isinstance(root, Sx.Var) and root.name in types and root.name not in bound:
                out.append(key)
        return out

    def chain(self, items: List[Tuple[str, Tuple[Fraction, Sx.Expr]]], const: Fraction, f_final: Optional[Dict[str, S.Formula]]) -> Sign:
        """Register `Σ coefficient·atom + constant` as a running sum, so the closure can walk it part by part."""
        parts: List[str] = []
        prev, key = None, None
        for n, (coef, x) in items:
            parts.append('%s*%s' % (coef, n))
            key = 'l:' + ' '.join(parts)
            if key not in self.terms:
                self.terms[key] = ('chain', prev, self.term_of(x), coef < 0)
                self.signs[key] = self.atom_sign(key)
            prev = key
        if const != 0:
            parts.append(str(const))
            key = 'l:' + ' '.join(parts)
            ckey = 'c:%s' % const
            self.terms.setdefault(ckey, ('const', 'P' if const > 0 else 'N'))
            if key not in self.terms:
                self.terms[key] = ('table', '+', prev, ckey)
                self.signs[key] = self.atom_sign(key)
            prev = key
        if f_final is not None:
            self.signs[key] = Sign(key, False, f_final)
        return self.signs[key]

    def keyed(self, e: Sx.Expr) -> Sign:
        """The sign of `e`, with the key the closure knows it by when it has one."""
        try:
            v = self.value(e, {})
        except NotGround:
            pass
        else:
            if isinstance(v, (bool, list)):
                raise NotLogic('this term is not a number')
            c = 'Z' if v == 0 else ('P' if v > 0 else 'N')
            return Sign(None, False, {L: (S.TRUE if L == c else S.FALSE) for L in LETTERS})
        try:
            p = self.poly(e)
        except NotLogic as why:
            if why.hole:
                raise
        else:
            f = {'P': S.le(S.P(1), p), 'N': S.le(p, S.P(-1)), 'Z': S.eq(p, S.P(0))}
            names = sorted(p[0])
            if not names or any(n.startswith('$') for n in names):
                return Sign(None, False, f)
            atoms = [(n, (Fraction(p[0][n]), Sx.Var(n, Sx.ZERO_SPAN))) for n in names]
            one = names[0]
            if len(atoms) == 1 and p[1] == 0 and abs(p[0][one]) in (1, -1):
                key = self.term_of(atoms[0][1][1])
                return self.alias(key, p[0][one] < 0)
            return self.chain(atoms, Fraction(p[1]), f)
        if isinstance(e, Sx.Un) and e.op == '−':
            inner = self.keyed(e.expr)
            return Sign(inner.key, not inner.swap, {L: inner.f[SWAP[L]] for L in LETTERS})
        form = self.linear(e)
        if form is not None:
            items = sorted(form[1].items())
            if not items:
                c = 'Z' if form[0] == 0 else ('P' if form[0] > 0 else 'N')
                return Sign(None, False, {L: (S.TRUE if L == c else S.FALSE) for L in LETTERS})
            if len(items) == 1 and form[0] == 0:
                return self.alias(self.term_of(items[0][1][1]), items[0][1][0] < 0)
            return self.chain(items, form[0], None)
        return self.atom_sign(self.term_of(e))

    def alias(self, key: str, swap: bool) -> Sign:
        inner = self.atom_sign(key)
        return Sign(key, swap, {L: inner.f[SWAP[L] if swap else L] for L in LETTERS})

    def sign_cmp(self, op: str, l: Sx.Expr, r: Sx.Expr) -> Tuple[str, Sign]:
        """The comparison brought to `t op 0`, with the sign of t."""
        if is_zero(l):
            s = self.keyed(r)
            return MIRROR[op], s
        if is_zero(r):
            return op, self.keyed(l)
        return op, self.keyed(mk('−', l, r))

    def fact_of(self, op: str, l: Sx.Expr, r: Sx.Expr) -> Optional[Tuple[Tuple[str, str], bool]]:
        """What a comparison states about a sign: ((key, letter), it holds), or None."""
        op, s = self.sign_cmp(op, l, r)
        if s.key is None:
            return None
        letter, truth = ZERO_LETTER[op]
        return ((s.key, SWAP[letter] if s.swap else letter), truth)

    def units(self, e: Sx.Expr, positive: bool, out: List[Tuple[Tuple[str, str], bool]]) -> None:
        """The sign facts a condition states outright when it holds (`positive`) or when it fails."""
        if isinstance(e, Sx.Bin):
            if e.op == '∧' or (e.op == '∨' and not positive):
                self.units(e.left, positive, out)
                self.units(e.right, positive, out)
                return
            if e.op == '→' and not positive:
                self.units(e.left, True, out)
                self.units(e.right, False, out)
                return
            if e.op in CMP_OPS:
                try:
                    fact = self.fact_of(e.op, e.left, e.right)
                except NotLogic:
                    return
                if fact is not None:
                    (key, letter), truth = fact
                    out.append(((key, letter), truth == positive))
                return
        if isinstance(e, Sx.Un) and e.op == '¬':
            self.units(e.expr, not positive, out)

    def table(self, op: str, ak: str, bk: str, bswap: bool, rk: str, facts: Dict[Tuple[str, str], bool]) -> bool:
        """The sign rules for `r = a op b`, as far as they follow from one or two facts at a time.
        `facts` grows in place.  Returns False when the facts contradict each other."""
        T = _SIGN[op]

        def A(L: str) -> Optional[bool]:
            return facts.get((ak, L))

        def bl(L: str) -> str:
            return SWAP[L] if bswap else L

        def put(side: str, L: str, v: bool) -> bool:
            k, letter = ((ak, L) if side == 'A' else (bk, bl(L))) if side != 'R' else (rk, L)
            old = facts.get((k, letter))
            if old is None:
                facts[(k, letter)] = v
                self.changed = True
                return True
            return old == v

        for (sa, sb), s in T.items():
            if A(sa) is True and facts.get((bk, bl(sb))) is True:
                if facts.get((rk, s)) is False:
                    return False
                if facts.get((rk, s)) is None and not put('R', s, True):
                    return False
        for r in LETTERS:
            for sa in LETTERS:
                ok = [sb for sb in LETTERS if T.get((sa, sb)) in (None, r)]
                if facts.get((rk, r)) is True and A(sa) is True:
                    for sb in LETTERS:
                        if sb not in ok and not put('B', sb, False):
                            return False
                    if len(ok) == 1 and not put('B', ok[0], True):
                        return False
                if facts.get((rk, r)) is True:
                    for sb in LETTERS:
                        s = T.get((sa, sb))
                        if s is not None and s != r and facts.get((bk, bl(sb))) is True and not put('A', sa, False):
                            return False
            for sb in LETTERS:
                ok = [sa for sa in LETTERS if T.get((sa, sb)) in (None, r)]
                if facts.get((rk, r)) is True and facts.get((bk, bl(sb))) is True:
                    for sa in LETTERS:
                        if sa not in ok and not put('A', sa, False):
                            return False
                    if len(ok) == 1 and not put('A', ok[0], True):
                        return False
        return True

    def close(self, facts: Dict[Tuple[str, str], bool]) -> bool:
        """Extend sign facts to a fixed point.  False when they contradict each other."""
        while True:
            self.changed = False
            for key, rule in self.terms.items():
                # a term is exactly one of positive, negative, zero
                known = [facts.get((key, L)) for L in LETTERS]
                if True in known:
                    if known.count(True) > 1:
                        return False
                    for i, L in enumerate(LETTERS):
                        if known[i] is None:
                            facts[(key, L)] = False
                            self.changed = True
                elif known.count(False) == 2:
                    facts[(key, LETTERS[known.index(None)])] = True
                    self.changed = True
                if rule is None:
                    continue
                if rule[0] == 'const':
                    if facts.get((key, rule[1])) is not True:
                        facts[(key, rule[1])] = True
                        self.changed = True
                elif rule[0] == 'neg' or (rule[0] == 'chain' and rule[1] is None):
                    inner, swap = (rule[1], True) if rule[0] == 'neg' else (rule[2], rule[3])
                    for L in LETTERS:
                        m = SWAP[L] if swap else L
                        a, b = facts.get((inner, m)), facts.get((key, L))
                        if a is not None and b is None:
                            facts[(key, L)] = a
                            self.changed = True
                        elif b is not None and a is None:
                            facts[(inner, m)] = b
                            self.changed = True
                        elif a is not None and a != b:
                            return False
                elif rule[0] == 'chain':
                    if not self.table('+', rule[1], rule[2], rule[3], key, facts):
                        return False
                elif rule[0] == 'table':
                    if not self.table(rule[1], rule[2], rule[3], False, key, facts):
                        return False
                elif rule[0] == 'mod':
                    # 0 ≤ a mod b once b ≠ 0
                    if facts.get((rule[2], 'Z')) is False and facts.get((key, 'N')) is None:
                        facts[(key, 'N')] = False
                        self.changed = True
            if not self.changed:
                return True

    def open_terms(self, types: Dict[str, Sx.Type], facts: Dict[Tuple[str, str], bool]) -> List[Tuple[str, Optional[str]]]:
        """(key, variable name or None) for each term whose sign is not settled: variables first, then
        other single terms, then sums.  `Checker.decide` splits on a few of them."""
        out = []
        for key in self.signs:
            if sum(facts.get((key, L)) is True for L in LETTERS) == 1:
                continue                                        # its sign is settled
            e = self.exprs.get(key)
            name = e.name if isinstance(e, Sx.Var) and e.name in types else None
            out.append((0 if name else (1 if key in self.exprs else 2), key, name))
        return [(key, name) for _, key, name in sorted(out)]

    def formula_for(self, op: str, s: Sign) -> S.Formula:
        Z, P, N = s.f['Z'], s.f['P'], s.f['N']
        return {'=': Z, '≠': S.NOT(Z), '>': P, '≥': S.NOT(N), '<': N, '≤': S.NOT(P)}[op]

    def compare(self, op: str, l: Sx.Expr, r: Sx.Expr) -> S.Formula:
        try:
            return cmp_form(op, self.poly(l), self.poly(r))
        except NotLogic as why:
            if why.hole:
                raise
            first = why
        if op in ('=', '≠') and self._b(self.sort_of(l)) is Sx.BOOL and self._b(self.sort_of(r)) is Sx.BOOL:
            # two Boolean conditions: the same truth value, or different ones
            try:
                fl, fr = self.form(l), self.form(r)
            except NotLogic:
                raise first
            return S.IFF(fl, fr) if op == '=' else S.NOT(S.IFF(fl, fr))
        op2, s = self.sign_cmp(op, l, r)
        return self.formula_for(op2, s)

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
                return self.compare(e.op, l, r)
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
    def __init__(self, decls: List[Sx.Decl], diags: List[Diag], goals: List[Goal], sigs: Dict[str, Sx.Type],
                 functions: Dict[str, List[Sx.Clause]], consts: Dict[str, Sx.Expr], prims: Dict[str, Sx.Type],
                 declared: Optional[Set[str]] = None) -> None:
        self.decls, self.diags, self.goals = decls, diags, goals
        self.sigs, self.functions, self.consts, self.prims = sigs, functions, consts, prims
        # `declared` names the primitives the file itself declares (as opposed to the prelude's)
        self.declared = declared if declared is not None else {n for n in prims if n not in PRELUDE_NAMES}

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
        assumed = sorted(self.declared & set(self.prims))
        if assumed:
            out['assumed'] = assumed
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


# ------------------------------------------------------------------ the standard prelude

# Each line is a contract the kernel trusts and every backend implements.  The leading integer
# parameters of a primitive are dimensions: they are inferred from the arguments, never written.
PRELUDE = '''\
prim abs : ℝ → {r : ℝ | r ≥ 0}
prim exp : ℝ → {r : ℝ | r > 0}
prim log : (x : ℝ | x > 0) → ℝ
prim sqrt : (x : ℝ | x ≥ 0) → {r : ℝ | r ≥ 0}
prim rsqrt : (x : ℝ | x > 0) → {r : ℝ | r > 0}
prim sigmoid : ℝ → {r : ℝ | r > 0 ∧ r < 1}
prim tanh : ℝ → {r : ℝ | r > −1 ∧ r < 1}
prim relu : ℝ → {r : ℝ | r ≥ 0}
prim toReal : ℤ → ℝ
prim toRealPos : (x : ℤ | x > 0) → {r : ℝ | r > 0}
prim round : ℝ → ℤ
prim sum : (n : ℤ) → Vec n ℝ → ℝ
prim min : (n : ℤ | n > 0) → Vec n ℝ → ℝ
prim max : (n : ℤ | n > 0) → Vec n ℝ → ℝ
prim dot : (n : ℤ) → Vec n ℝ → Vec n ℝ → ℝ
prim norm : (n : ℤ | n > 0) → Vec n ℝ → {r : ℝ | r ≥ 0}
prim vscale : (n : ℤ) → ℝ → Vec n ℝ → Vec n ℝ
prim vadd : (n : ℤ) → Vec n ℝ → Vec n ℝ → Vec n ℝ
prim matmul : (m : ℤ) → (k : ℤ) → (n : ℤ) → Vec m (Vec k ℝ) → Vec k (Vec n ℝ) → Vec m (Vec n ℝ)
prim mvmul : (m : ℤ) → (n : ℤ) → Vec m (Vec n ℝ) → Vec n ℝ → Vec m ℝ
prim madd : (m : ℤ) → (n : ℤ) → Vec m (Vec n ℝ) → Vec m (Vec n ℝ) → Vec m (Vec n ℝ)
prim mscale : (m : ℤ) → (n : ℤ) → ℝ → Vec m (Vec n ℝ) → Vec m (Vec n ℝ)
prim transpose : (m : ℤ) → (n : ℤ) → Vec m (Vec n ℝ) → Vec n (Vec m ℝ)
prim softmax : (n : ℤ | n > 0) → Vec n ℝ → {z : Vec n ℝ | min z ≥ 0 ∧ sum z = 1}
prim msoftmax : (m : ℤ) → (n : ℤ | n > 0) → Vec m (Vec n ℝ) → Vec m {r : Vec n ℝ | min r ≥ 0 ∧ sum r = 1}
'''
_PRELUDE: List[Sx.Decl] = Sx.parse_program(PRELUDE)
PRELUDE_NAMES = frozenset(d.name for d in _PRELUDE)


def prelude() -> List[Sx.Decl]:
    return _PRELUDE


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
        self.prims: Dict[str, Sx.Type] = {}
        self.declared: Set[str] = set()                 # primitives the file declares
        self.replaced: Set[str] = set()                  # prelude primitives the file gives a new type
        self.defined: Set[str] = set()
        self.current: Optional[str] = None
        self.params: List[Tuple[Optional[str], Sx.Type]] = []
        self.clause_params: List[str] = []
        self.measure_idx: List[int] = []
        self.measure_names: List[str] = []
        self.made_holes = 0
        self.free_values: Dict[str, float] = {}

    base = staticmethod(base)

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
        logic = Logic(self.consts, self.names | set(ctx.types), set(ctx.types), ctx.types, self.sigs)
        self.free_values = {}
        try:
            hyps = [logic.form(h) for h in ctx.hyps]
            g = logic.form(goal)
        except NotLogic as why:
            return ('pending', None) if why.hole else ('unknown', why.reason)
        budget = 'the condition is beyond the checker’s search budget'

        def solve(more: List[S.Formula]) -> Tuple[str, object]:
            try:
                return S.satisfiable(S.and_all(hyps + logic.extra + more + [S.NOT(g)]))
            except S.Unknown:
                return ('unknown', None)

        status, model = solve([])
        if status == 'unknown':
            return ('unknown', budget)
        if status == 'unsat':
            return ('valid', None)
        if not logic.approx:
            # Nothing was approximated, so the solver's example is a real input.
            return ('invalid', self.example(ctx, model, {}))
        if logic.opaque:
            # A call was treated as an unknown value, so the solver's example is not a real input.
            return ('unknown', 'the condition depends on the result of a call, which the checker cannot compute here')
        # The sign layer.  What the hypotheses state outright, then everything that follows from it.
        stated: List[Tuple[Tuple[str, str], bool]] = []
        for h in ctx.hyps:
            logic.units(h, True, stated)
        facts: Dict[Tuple[str, str], bool] = {}
        for (key, letter), value in stated:
            if facts.get((key, letter)) is not None and facts[(key, letter)] != value:
                return ('valid', None)                      # the hypotheses contradict each other
            facts[(key, letter)] = value
        if not logic.close(facts):
            return ('valid', None)
        more = logic.stated(facts)
        status, model = solve(more)
        if status == 'unknown':
            return ('unknown', budget)
        if status == 'unsat':
            return ('valid', None)
        # Split on the sign of a few terms that are not settled, three cases each.  The cases cover
        # everything, so if every one of them is impossible or refuted, the condition holds.
        terms = logic.open_terms(ctx.types, facts)[:4]
        found = None
        for combo in itertools.product(LETTERS, repeat=len(terms)):
            case = dict(facts)
            for (key, _), letter in zip(terms, combo):
                case[(key, letter)] = True
            if not logic.close(case):
                continue                                   # no value has these signs
            st, m = solve(logic.stated(case) + self.links([(name, L) for (_, name), L in zip(terms, combo) if name], ctx.types))
            if st != 'unsat':
                found = (st, m, case)
                break
        if found is None:
            return ('valid', None)
        status, model, facts = found
        if status == 'unknown':
            return ('unknown', budget)
        return self.counterexample(ctx, logic, model, facts, ctx.hyps, goal)

    @staticmethod
    def links(cases: List[Tuple[str, str]], types: Dict[str, Sx.Type]) -> List[S.Formula]:
        """What the cases on integer variables say in arithmetic: a positive integer is at least 1,
        a negative one at most −1."""
        out = []
        for name, letter in cases:
            if base(types[name]) is Sx.INT:
                p = S.P(0, {name: 1})
                out.append({'P': S.le(S.P(1), p), 'N': S.le(p, S.P(-1)), 'Z': S.eq(p, S.P(0))}[letter])
        return out

    @staticmethod
    def breaks(logic: Logic, hyps: List[Sx.Expr], goal: Sx.Expr, env: Dict[str, object], free: Dict[str, float]) -> bool:
        """Whether these values really satisfy every hypothesis and fail the goal, by exact evaluation."""
        try:
            return all(logic.value(h, env, 'x', free) for h in hyps) and not logic.value(goal, env, 'x', free)
        except NotGround:
            return False

    def example(self, ctx: Ctx, model: dict, reals: Dict[str, float]) -> dict:
        out = {}
        for name, tau in ctx.types.items():
            b = base(tau)
            if isinstance(b, Sx.TyBase):
                out[name] = model.get(name, False if b is Sx.BOOL else reals.get(name, 0.0 if b is Sx.REAL else 0))
        return out

    def counterexample(self, ctx: Ctx, logic: Logic, model: dict, facts: Dict[Tuple[str, str], bool],
                       hyps: List[Sx.Expr], goal: Sx.Expr) -> Tuple[str, object]:
        """The abstraction's example is not yet a real input.  Real numbers are tried in the signs the
        example gives them, and kept only when exact evaluation shows they really break the condition."""
        def by_model(key: str) -> Optional[str]:
            return next((L for L in LETTERS if model.get(logic.bvars.get((key, L), '')) is True), None)

        for scale in (1.0, 0.5):
            reals = {}
            for name, tau in ctx.types.items():
                if base(tau) is Sx.REAL:
                    key = 'a:' + name
                    letter = next((L for L in LETTERS if facts.get((key, L)) is True), None) or by_model(key)
                    reals[name] = {'P': 1.0, 'N': -1.0}.get(letter, 0.0) * (scale if letter else 1.0)
            # elements of input sequences, in the signs the example gives them
            free = {logic.text_of(key): {'P': 1.0, 'N': -1.0}.get(by_model(key), 0.0) * scale
                    for key in logic.free_elements(ctx.types, ctx.defs)}
            trial = self.example(ctx, model, reals)
            if self.breaks(logic, hyps, goal, trial, free):
                self.free_values = free
                return ('invalid', trial)
        return ('unknown', 'it needs more about the signs of its terms than the checker can derive')

    def walkthrough(self, goal: Sx.Expr, env: dict, types: Dict[str, Sx.Type]) -> List[dict]:
        """The numbers behind a failed condition: every comparison that is false for these values,
        with the value of each of its sides."""
        logic = Logic(self.consts, set(), set(types), types, self.sigs)
        out = []
        free = self.free_values
        for part in Sx.walk(goal):
            if not (isinstance(part, Sx.Bin) and part.op in CMP_OPS):
                continue
            try:
                if logic.value(part, env, 'x', free):
                    continue
            except NotGround:
                continue
            for side in (part.left, part.right):
                if isinstance(side, (Sx.Var, Sx.IntLit, Sx.RealLit)):
                    continue
                try:
                    v = logic.value(side, env, 'x', free)
                except NotGround:
                    continue
                shown = plain(v)
                out.append({'expr': Sx.show(side), 'value': float(shown) if logic.is_real(side) else shown})
            out.append({'expr': Sx.show(part), 'value': False})
        return out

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
        self.diag(code, message, span, needed=needed, known=self.known(ctx), counterexample=info,
                  walkthrough=self.walkthrough(goal, info, ctx.types), repairs=repairs)
        return status

    # -- program structure

    def run(self) -> Report:
        prelude_ids = {id(d) for d in _PRELUDE}
        for d in self.decls:                                 # the prelude, checked against itself
            if id(d) in prelude_ids:
                self.declare(d, trusted=True)
        self.current = None
        for d in self.decls:
            if id(d) in prelude_ids:
                try:
                    self.check_type_wf(d.type, {}, d.span)
                except Problem as p:
                    self.diag(p.code, p.message, p.span)
        for d in self.decls:                                 # then the file
            if id(d) not in prelude_ids and isinstance(d, (Sx.Sig, Sx.Prim)):
                self.declare(d)
        self.current = None
        for d in self.decls:
            if id(d) not in prelude_ids and isinstance(d, (Sx.Sig, Sx.Prim)):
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
            if d.name in self.prims:
                self.current = None
                self.diag('E-ORDER', '`%s` is a primitive: the backend implements it, so it cannot be defined by clauses' % d.name, d.span)
                continue
            if d.name in self.defined:
                self.current = None
                self.diag('E-ORDER', 'the clauses of `%s` must be consecutive and follow its signature' % d.name, d.span)
                continue
            functions[d.name] = group
            self.check_group(d.name, group, measure)
            self.defined.add(d.name)
        self.current = None
        return Report(self.decls, self.diags, self.goals, self.sigs, functions, self.consts, self.prims, self.declared)

    def declare(self, d: Sx.Decl, trusted: bool = False) -> None:
        """A signature or a primitive.  A definition in the file replaces a primitive of the prelude
        that has the same name: from then on calls are checked against the file's own type, and its clauses."""
        name, kind = d.name, 'a primitive' if isinstance(d, Sx.Prim) else 'declared'
        if not trusted:
            if name in FORMS:
                self.diag('E-DUP', '`%s` is a form of the language and cannot be declared again here. Use another name.' % name, d.span)
                return
            if name in self.sigs and name not in PRELUDE_NAMES:
                self.diag('E-DUP', '`%s` is declared twice' % name, d.span)
                return
            if name in self.sigs:
                self.replaced.add(name)
            self.prims.pop(name, None)
            self.defined.discard(name)
            if isinstance(d, Sx.Prim):
                self.declared.add(name)
        self.sigs[name] = d.type
        if isinstance(d, Sx.Prim):
            self.prims[name] = d.type
            self.defined.add(name)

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
        if isinstance(t, Sx.TyVec):
            self.check_in_type(t.n, Sx.INT, None, Sx.INT, bound, span, 'the length of a Vec')
            self.check_type_wf(t.elem, bound, span)
            return
        if isinstance(t, Sx.TyRefine):
            if not isinstance(t.base, (Sx.TyBase, Sx.TyVec)):
                raise Problem('E-TYPE', 'a refinement narrows ℤ, ℝ, 𝔹, 𝕊 or a sequence', span)
            self.check_in_type(t.pred, Sx.BOOL, t.name, t.base, bound, span, 'the condition of a refinement')
            if isinstance(t.base, Sx.TyVec):
                self.check_in_type(t.base.n, Sx.INT, None, Sx.INT, bound, span, 'the length of a Vec')
                self.check_type_wf(t.base.elem, bound, span)
            return
        raise Problem('E-TYPE', 'not a type', span)

    def check_in_type(self, e: Sx.Expr, tau: Sx.Type, binder: Optional[str], binder_type: Sx.Type,
                      bound: Dict[str, Sx.Type], span: Optional[Sx.Span], what: str) -> None:
        """A condition or a length inside a type must be well typed, and total: it must be
        evaluable for every value of the names it mentions."""
        if any(isinstance(x, Sx.Hole) for x in Sx.walk(e)):
            raise Problem('E-TYPE', 'a type cannot contain a hole', span)
        constants = self.zero_arg_constants()
        for name in Sx.free_vars(e) - {binder}:
            if name not in bound and name not in constants and name not in self.prims:
                raise Problem('E-TYPE', '`%s` in a type is not bound here. A type may mention its own binders, '
                                         'constants declared with a signature, and primitives.' % name, span)
        env: Dict[str, Sx.Type] = {n: self.sigs[n] for n in constants}
        env.update({n: t for n, t in self.prims.items() if n not in env})
        env.update(bound)
        if binder is not None:
            env[binder] = binder_type
        hyps: List[Sx.Expr] = []
        for name, ty in bound.items():
            hyps += self.refine_hyp(ty, name)
        previous, self.current = self.current, None
        before = len(self.diags)
        try:
            self.check(e, tau, Ctx(env, hyps, {}))
        except Problem as p:
            raise Problem('E-TYPE', '%s must be a 𝔹 condition: %s' % (what, p.message), span)
        finally:
            self.current = previous
        if len(self.diags) > before:
            first = self.diags[before]
            del self.diags[before:]
            raise Problem('E-TYPE', '%s cannot be evaluated for every value it may meet: %s' % (what, first.message), span)

    def zero_arg_constants(self) -> Set[str]:
        return {n for n, t in self.sigs.items() if not isinstance(t, Sx.TyFun)}

    flatten = staticmethod(flatten)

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
                          known=self.known(ctxs[0]), counterexample=info, walkthrough=self.walkthrough(goal, info, ctxs[0].types),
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
        base_ctx = Ctx(types, hyps, {})
        if cl.guard is not None:
            self.check(cl.guard, Sx.BOOL, base_ctx)
        unguarded_before = any(g is None for g in earlier)
        if unguarded_before:
            self.diag('W-UNREACH', 'an earlier clause of `%s` has no guard, so this clause can never run' % fname, cl.span)
        elif cl.guard is not None:
            before = [neg(g) for g in earlier if g is not None]
            status, info = self.decide(base_ctx, neg(conj(before + [cl.guard])))
            if status == 'valid':
                self.diag('W-UNREACH', 'no input reaches this clause of `%s`: its guard excludes everything the earlier clauses left' % fname,
                          cl.guard.span, guard=Sx.show(cl.guard), known=self.known(base_ctx))
            else:
                if status == 'invalid':
                    for j, g in enumerate(earlier):
                        if g is None:
                            continue
                        pre = [neg(h) for h in earlier[:j] if h is not None]
                        overlap, _ = self.decide(base_ctx, neg(conj(pre + [g, cl.guard])))
                        if overlap == 'invalid':             # some input satisfies both guards
                            self.diag('W-OVERLAP', 'this clause overlaps clause %d of `%s`: inputs satisfying both guards take clause %d, the first match' % (
                                j + 1, fname, j + 1), cl.guard.span, guard=Sx.show(cl.guard), other=Sx.show(g))
                            break
                rest = [h for h in conjuncts(cl.guard)]
                for k, c in enumerate(rest):
                    others = rest[:k] + rest[k + 1:]
                    redundant, _ = self.decide(base_ctx.with_hyps(others), c)
                    if redundant == 'valid':
                        self.diag('W-REDUNDANT', 'this conjunct always holds here and can be dropped', getattr(c, 'span', None), conjunct=Sx.show(c))
        expected = result
        for (x, _), p in zip(params, cl.params):
            if x is not None and x in Sx.type_vars(expected):
                expected = Sx.subst_type(expected, x, named(p), self.names)
        body_ctx = base_ctx.with_hyps([cl.guard]) if cl.guard is not None else base_ctx
        self.check(cl.body, expected, body_ctx)
        return base_ctx

    # -- expressions

    def check(self, e: Sx.Expr, tau: Sx.Type, ctx: Ctx) -> None:
        self._check(e, tau, ctx)
        if e.ty is None:
            e.ty = tau                                     # what was inferred inside is more precise; keep it

    def _check(self, e: Sx.Expr, tau: Sx.Type, ctx: Ctx) -> None:
        if isinstance(e, Sx.Hole):
            self.add_goal(e, tau, ctx)
            return
        if isinstance(e, Sx.Ann):
            self.check_type_wf(e.type, dict(ctx.types), e.span)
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
        want = base(tau)
        if isinstance(e, Sx.VecLit) and isinstance(want, Sx.TyVec):
            for x in e.elems:                                  # the expected element type is known, so holes inside get it
                self.check(x, want.elem, ctx)
            return
        if isinstance(e, Sx.Bin) and e.op in BOOL_OPS and base(tau) is Sx.BOOL:
            self.bool_op(e, ctx, check=True)
            return
        # the expected type is passed down, so that a hole which is an operand of arithmetic gets it
        self.accepts(self.infer(e, ctx, tau if base(tau) in (Sx.INT, Sx.REAL) else None), tau, ctx, e)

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
        # A part of `e` may carry a condition of its own, from a callee's contract or an annotation.
        # It has been established, so it is known here.
        seen = {Sx.show(h) for h in ctx.hyps}
        inner = []
        for x in Sx.walk(e):
            p = self.refinement_of(x) if x is not e else None
            if p is not None and Sx.show(p) not in seen:
                seen.add(Sx.show(p))
                inner.append(p)
        if inner:
            ctx = ctx.with_hyps(inner)
        bs, bt = base(sigma), base(tau)
        if bs is Sx.INT and bt is Sx.REAL and int_literal(e) is not None:
            return                                             # a literal is exact: `x > 0` for a real x
        if isinstance(bt, Sx.TyVec):
            if not isinstance(bs, Sx.TyVec):
                raise Problem('E-TYPE', 'expected %s, found %s%s' % (Sx.show_type(tau), Sx.show_type(sigma), where), e.span)
            self.accept_shape(bs, bt, ctx, e, code, where)
        elif isinstance(bs, Sx.TyVec) or bs is not bt:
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

    def accept_shape(self, bs: Sx.TyVec, bt: Sx.TyVec, ctx: Ctx, e: Sx.Expr, code: str, where: str) -> None:
        """`e` is a sequence of type `bs`; `bt` is the shape expected here.  Same length, and every
        element of the expected element type, which is checked for one arbitrary index."""
        need = mk('=', bs.n, bt.n)
        text = '%s = %s' % (Sx.show(bs.n), Sx.show(bt.n))
        self.obligation(ctx, need, e.span, code, text,
                        '`%s`%s has %s element(s), and %s are expected here.' % (Sx.show(e), where, Sx.show(bs.n), Sx.show(bt.n)), None)
        if isinstance(e, Sx.VecLit):
            for x in e.elems:
                self.check(x, bt.elem, ctx)
            return
        j = Sx.fresh('j', self.names | set(ctx.types))
        types = dict(ctx.types)
        types[j] = Sx.INT
        bounds = [mk('≤', Sx.IntLit(0, Sx.ZERO_SPAN), named(j)), mk('<', named(j), bs.n)]
        self.accepts(bs.elem, bt.elem, Ctx(types, ctx.hyps + bounds, ctx.defs), Sx.Index(e, named(j), e.span),
                     code, where + ' (an element)')

    def infer(self, e: Sx.Expr, ctx: Ctx, want: Optional[Sx.Type] = None) -> Sx.Type:
        """The type of `e`.  `want`, when given, is the type expected here; only a hole makes use of it."""
        tau = self._infer(e, ctx, want)
        e.ty = tau
        return tau

    def _infer(self, e: Sx.Expr, ctx: Ctx, want: Optional[Sx.Type] = None) -> Sx.Type:
        if isinstance(e, Sx.IntLit):
            return Sx.INT
        if isinstance(e, Sx.RealLit):
            return Sx.REAL
        if isinstance(e, Sx.BoolLit):
            return Sx.BOOL
        if isinstance(e, Sx.StrLit):
            return Sx.STR
        if isinstance(e, Sx.Var):
            if e.name in ctx.types:
                return ctx.types[e.name]
            if e.name in FORMS and e.name not in self.defined:
                raise Problem('E-TYPE', '`%s` is a form: write `%s`' % (e.name, FORM_USE[e.name]), e.span)
            if e.name in self.sigs and (e.name in self.defined or e.name == self.current):
                return self.sigs[e.name]
            if e.name in self.replaced:
                raise Problem('E-ORDER', '`%s` is declared in this file with a new type but never defined. Define it by clauses, or write '
                                         '`prim %s : …` to keep the backend’s implementation under the new contract.' % (e.name, e.name), e.span)
            if e.name in self.sigs:
                raise Problem('E-ORDER', '`%s` is defined later in this file. A definition may only use what comes before it, or itself.' % e.name, e.span)
            raise Problem('E-UNBOUND', 'nothing is named `%s`' % e.name, e.span)
        if isinstance(e, Sx.Un):
            if e.op == '−':
                t = base(self.infer(e.expr, ctx))
                if t not in (Sx.INT, Sx.REAL):
                    raise Problem('E-TYPE', '`−` negates an integer or a real number; `%s` is %s' % (Sx.show(e.expr), Sx.show_type(t)), e.span)
                return t
            if e.op == '#':
                shape = base(self.infer(e.expr, ctx))
                if not isinstance(shape, Sx.TyVec):
                    raise Problem('E-TYPE', '`#` gives the length of a sequence; `%s` is %s' % (Sx.show(e.expr), Sx.show_type(shape)), e.span)
                return Sx.INT
            self.check(e.expr, Sx.BOOL, ctx)
            return Sx.BOOL
        if isinstance(e, Sx.Bin):
            return self.infer_bin(e, ctx, want)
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
        if isinstance(e, Sx.VecLit):
            if not e.elems:
                raise Problem('E-TYPE', 'a sequence literal needs at least one element, so that its length is known', e.span)
            types = [self.infer(x, ctx) for x in e.elems]
            texts = [Sx.show_type(t) for t in types]
            if all(t == texts[0] for t in texts):
                return Sx.TyVec(Sx.IntLit(len(e.elems), Sx.ZERO_SPAN), types[0])
            shapes = [Sx.show_type(base(t)) for t in types]
            if all(s == shapes[0] for s in shapes) and isinstance(base(types[0]), Sx.TyBase):
                return Sx.TyVec(Sx.IntLit(len(e.elems), Sx.ZERO_SPAN), base(types[0]))
            raise Problem('E-TYPE', 'the elements of a sequence must have the same type; here they are %s' % ', '.join(texts), e.span)
        if isinstance(e, Sx.Index):
            shape = base(self.infer(e.vec, ctx))
            if not isinstance(shape, Sx.TyVec):
                raise Problem('E-TYPE', 'only a sequence has elements; `%s` is %s' % (Sx.show(e.vec), Sx.show_type(shape)), e.span)
            self.check(e.idx, Sx.INT, ctx)
            need = conj([mk('≤', Sx.IntLit(0, Sx.ZERO_SPAN), e.idx), mk('<', e.idx, shape.n)])
            text = Sx.show(need)
            self.obligation(ctx, need, e.span, 'E-COND', text,
                            '`%s` needs `0 ≤ i < %s`, and that does not follow from what is known here.' % (Sx.show(e), Sx.show(shape.n)), None)
            return shape.elem
        if isinstance(e, Sx.Hole):
            if want is not None and base(want) in (Sx.INT, Sx.REAL):
                self.add_goal(e, want, ctx)                   # an operand of arithmetic: its type is known here
                return want
            raise Problem('E-HOLE', 'the hole `?%s` has no expected type here. Annotate it, for example `(?%s : ℤ)`.' % (e.name, e.name), e.span)
        raise Problem('E-TYPE', 'cannot type this expression', getattr(e, 'span', None))

    def infer_arith(self, e: Sx.Bin, ctx: Ctx, want: Optional[Sx.Type] = None) -> Sx.Type:
        left = base(self.infer(e.left, ctx, want))
        if not isinstance(left, Sx.TyBase) or left not in (Sx.INT, Sx.REAL):
            raise Problem('E-TYPE', '`%s` is arithmetic on integers or real numbers; `%s` is %s' % (
                e.op, Sx.show(e.left), Sx.show_type(left)), e.span)
        right = None
        if left is Sx.INT and int_literal(e.left) is not None and not isinstance(e.right, (Sx.Hole, Sx.Ann)):
            right = base(self.infer(e.right, ctx, want))      # `2 · x` is real when x is
            if right is Sx.REAL:
                left = Sx.REAL
        if left is Sx.REAL and e.op == 'mod':
            raise Problem('E-TYPE', '`mod` is remainder of integers; to divide real numbers, use `/`', e.span)
        if right is None:
            self.check(e.right, left, ctx)
        else:
            self.accepts(right, left, ctx, e.right, code='E-TYPE')
        if e.op in ('/', 'mod'):
            zero = Sx.IntLit(0, Sx.ZERO_SPAN) if left is Sx.INT else Sx.RealLit(0.0, '0.0', Sx.ZERO_SPAN)
            need = mk('≠', e.right, zero)
            text = Sx.show(need)
            # what the divisor's own type says about it is part of the goal, not of what is known
            known = self.refinement_of(e.right)
            self.obligation(ctx, mk('→', known, need) if known is not None else need, e.span, 'E-COND', text,
                            '`%s` needs `%s`, and that does not follow from what is known here.' % (Sx.show(e), text), e.span)
        return left

    def refinement_of(self, e: Sx.Expr) -> Optional[Sx.Expr]:
        """The condition the type checker gave `e`'s type, stated about `e`; None when there is none."""
        t = getattr(e, 'ty', None)
        if isinstance(t, Sx.TyRefine):
            return Sx.subst(t.pred, t.name, e, self.names)
        return None

    def float_check(self, e: Sx.Bin, ctx: Ctx) -> None:
        """A comparison of closed real terms is decided exactly, over the real numbers.  The backends
        compute it in float64, which can disagree.  Say so when it does."""
        logic = Logic(self.consts, set(), set(), {}, self.sigs)
        try:
            if not (logic.is_real(e.left) or logic.is_real(e.right)):
                return
            exact, in_float = logic.value(e, {}, 'x'), logic.value(e, {}, 'f')
        except NotGround:
            return
        if exact is True and in_float is False:
            self.diag('W-FLOAT', '`%s` holds for the real numbers this checker reasons about, and does not hold in float64, '
                                 'which the Python and PyTorch backends use. Compare with a tolerance, or on integers.' % Sx.show(e), e.span)

    def bool_op(self, e: Sx.Bin, ctx: Ctx, check: bool) -> Sx.Type:
        """`l ∧ r`, `l ∨ r`, `l → r`, `l ↔ r`.  They are evaluated left to right and stop early, so the
        right side is only ever evaluated when the left has made its value sure: check it knowing that."""
        l, r = e.left, e.right
        self.check(l, Sx.BOOL, ctx) if check else self.infer(l, ctx)
        under = {'∧': [l], '∨': [neg(l)], '→': [l]}.get(e.op)
        if check:
            self.check(r, Sx.BOOL, ctx if under is None else ctx.with_hyps(under))
        else:
            self.infer(r, ctx if under is None else ctx.with_hyps(under))
        return Sx.BOOL

    def infer_bin(self, e: Sx.Bin, ctx: Ctx, want: Optional[Sx.Type] = None) -> Sx.Type:
        op = e.op
        if op in ('+', '−', '·', '/', 'mod'):
            return self.infer_arith(e, ctx, want)
        if op in CMP_OPS:
            left = base(self.infer(e.left, ctx))
            if isinstance(left, Sx.TyVec):
                raise Problem('E-TYPE', 'sequences cannot be compared', e.span)
            if not isinstance(left, Sx.TyBase):
                raise Problem('E-TYPE', 'functions cannot be compared', e.span)
            self.check(e.right, left, ctx)
            self.float_check(e, ctx)
            return Sx.BOOL
        return self.bool_op(e, ctx, check=False)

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
        shapes = [Sx.show_type(base(t)) for t in tys]
        if not all(s == shapes[0] for s in shapes) or not isinstance(base(tys[0]), Sx.TyBase):
            raise Problem('E-TYPE', 'the branches of this `if` have different types: %s' %
                          ', '.join(Sx.show_type(t) for t in tys), e.span)
        b = base(tys[0])
        z = Sx.fresh('z', self.names | set(ctx.types))
        parts = []
        for cond, t in zip(conds, tys):
            pred = Sx.subst(t.pred, t.name, named(z), self.names) if isinstance(t, Sx.TyRefine) else Sx.BoolLit(True, Sx.ZERO_SPAN)
            parts.append(mk('→', cond, pred))
        return Sx.TyRefine(z, b, conj(parts))

    def infer_app(self, e: Sx.App, ctx: Ctx) -> Sx.Type:
        if isinstance(e.head, Sx.Var) and e.head.name in FORMS and e.head.name not in self.defined:
            return self.infer_form(e, ctx)
        ft = self.infer(e.head, ctx)
        if not isinstance(ft, Sx.TyFun):
            raise Problem('E-TYPE', 'only functions can be applied', e.span)
        fname = e.head.name if isinstance(e.head, Sx.Var) else 'this function'
        args = list(e.args)
        types: Dict[int, Sx.Type] = {}
        if isinstance(e.head, Sx.Var) and e.head.name in self.prims:
            ft, types = self.infer_dimensions(e, ft, ctx)
        k = 0
        while isinstance(ft, Sx.TyFun) and args:
            arg = args.pop(0)
            k += 1
            pname = ft.param or (ft.ptype.name if isinstance(ft.ptype, Sx.TyRefine) else None)
            if isinstance(arg, (Sx.Hole, Sx.Ann)):
                # the expected type is known here, so a hole becomes a goal and an annotation is checked against it
                self.check(arg, ft.ptype, ctx)
            else:
                sigma = types[id(arg)] if id(arg) in types else self.infer(arg, ctx)
                self.accepts(sigma, ft.ptype, ctx, arg, code='E-COND',
                             where=' (to be passed as argument %d of `%s`)' % (k, fname), split=e.span)
            ft = Sx.subst_type(ft.rtype, pname, arg, self.names) if pname is not None and pname in Sx.type_vars(ft.rtype) else ft.rtype
        if args:
            raise Problem('E-ARITY', '`%s` is given %d argument(s) more than it takes' % (fname, len(args)), e.span)
        if isinstance(e.head, Sx.Var) and e.head.name == self.current and self.params:
            self.check_termination(e, ctx)
        return ft

    def infer_dimensions(self, e: Sx.App, ft: Sx.Type, ctx: Ctx) -> Tuple[Sx.Type, Dict[int, Sx.Type]]:
        """The dimensions of a primitive (its leading integer parameters) are read off the shapes of
        its arguments.  Returns the rest of its type and the argument types found on the way."""
        fname = e.head.name
        params, _ = self.flatten(ft)
        k = dimensions(ft)
        leading, rest = params[:k], params[k:]
        if len(e.args) == len(params):
            return ft, {}                                      # the dimensions are written out in full
        if len(e.args) != len(rest):
            names = ', '.join('`%s`' % (x or '_') for x, _ in leading)
            raise Problem('E-ARITY', '`%s` takes %d argument(s). Its dimension%s %s %s inferred from them and not written: `%s`.' % (
                fname, len(rest), 's' if k > 1 else '', names, 'are' if k > 1 else 'is',
                ' '.join([fname] + ['…'] * len(rest))), e.span)
        found: Dict[str, Sx.Expr] = {}
        types: Dict[int, Sx.Type] = {}
        for (x, ptype), arg in zip(rest, e.args):
            if isinstance(arg, Sx.Hole):
                continue                                     # it takes the parameter's type; the other arguments give the shape
            actual = arg.type if isinstance(arg, Sx.Ann) else self.infer(arg, ctx)
            types[id(arg)] = actual
            self.unify(fname, ptype, actual, found, e.span)
        for x, ptype in leading:
            if x is None or x not in found:
                how = '. Give the argument its type, for example `(?h : Vec 3 ℝ)`' if any(isinstance(a, Sx.Hole) for a in e.args) else \
                    ': they must be sequences'
                raise Problem('E-ARITY', 'the dimensions of `%s` cannot be inferred from these arguments%s' % (fname, how), e.span)
            if isinstance(ptype, Sx.TyRefine):
                self.accepts(Sx.INT, ptype, ctx, found[x], code='E-COND', where=' (the dimension `%s` of `%s`)' % (x, fname))
        t = ft
        for (x, _), value in zip(leading, [found[x] for (x, _) in leading]):
            if x is not None and x in Sx.type_vars(t.rtype):
                t = Sx.subst_type(t.rtype, x, value, self.names)
            else:
                t = t.rtype
        return t, types

    def unify(self, fname: str, p: Sx.Type, a: Sx.Type, found: Dict[str, Sx.Expr], span: Optional[Sx.Span]) -> None:
        """Match a parameter's type against an argument's type, reading off the lengths it names."""
        p, a = base(p), base(a)
        if isinstance(p, Sx.TyVec) and isinstance(a, Sx.TyVec):
            if isinstance(p.n, Sx.Var):
                text = Sx.show(a.n)
                if p.n.name in found:
                    if Sx.show(found[p.n.name]) != text:
                        raise Problem('E-TYPE', 'the shapes of the arguments of `%s` do not agree: a length would have to be '
                                                  '%s and %s at the same time' % (fname, Sx.show(found[p.n.name]), text), span)
                else:
                    found[p.n.name] = a.n
            self.unify(fname, p.elem, a.elem, found, span)

    def infer_form(self, e: Sx.App, ctx: Ctx) -> Sx.Type:
        name, a = e.head.name, e.args
        if len(a) != FORM_ARITY[name]:
            raise Problem('E-ARITY', '`%s` takes %d argument(s): `%s`' % (name, FORM_ARITY[name], FORM_USE[name]), e.span)
        if name == 'map':
            params, rho = self.function_params(a[0], 1, 'map', e, ctx)
            shape = self.vector_arg(a[1], 'the second argument of `map`', ctx)
            self.pointwise(params[0][1], shape, ctx, a[1], ' (an element, to be passed to `%s` in `map`)' % Sx.show(a[0]))
            if params[0][0] is not None and params[0][0] in Sx.type_vars(rho):
                raise Problem('E-FRAGMENT', 'the result type of `%s` depends on its argument, so the element type of `map %s` cannot be stated' % (
                    Sx.show(a[0]), Sx.show(a[0])), e.span)
            return Sx.TyVec(shape.n, rho)
        if name == 'zipWith':
            params, rho = self.function_params(a[0], 2, 'zipWith', e, ctx)
            u, v = self.vector_arg(a[1], 'the second argument of `zipWith`', ctx), self.vector_arg(a[2], 'the third argument of `zipWith`', ctx)
            need = mk('=', u.n, v.n)
            text = Sx.show(need)
            self.obligation(ctx, need, e.span, 'E-COND', text,
                            '`zipWith` needs its two sequences to have the same length: %s, and that does not follow from what is known here.' % text, None)
            if Sx.type_vars(rho):
                raise Problem('E-FRAGMENT', 'the result type of `%s` depends on its arguments, so the element type of `zipWith` cannot be stated' % Sx.show(a[0]), e.span)
            if isinstance(a[1], Sx.VecLit) and isinstance(a[2], Sx.VecLit):
                for x, y in zip(a[1].elems, a[2].elems):
                    self.check(x, params[0][1], ctx)
                    self.check(y, params[1][1], ctx)
            else:
                j = Sx.fresh('j', self.names | set(ctx.types))
                types = dict(ctx.types)
                types[j] = Sx.INT
                bounds = [mk('≤', Sx.IntLit(0, Sx.ZERO_SPAN), named(j)), mk('<', named(j), u.n), mk('<', named(j), v.n)]
                inner = Ctx(types, ctx.hyps + bounds, ctx.defs)
                self.accepts(u.elem, params[0][1], inner, Sx.Index(a[1], named(j), e.span), 'E-COND',
                             ' (an element, to be passed as argument 1 of `%s` in `zipWith`)' % Sx.show(a[0]))
                self.accepts(v.elem, params[1][1], inner, Sx.Index(a[2], named(j), e.span), 'E-COND',
                             ' (an element, to be passed as argument 2 of `%s` in `zipWith`)' % Sx.show(a[0]))
            return Sx.TyVec(u.n, rho)
        if name == 'fold':
            params, rho = self.function_params(a[0], 2, 'fold', e, ctx)
            shape = self.vector_arg(a[2], 'the third argument of `fold`', ctx)
            if Sx.type_vars(rho) or Sx.show_type(rho) != Sx.show_type(params[0][1]):
                raise Problem('E-FRAGMENT', 'in `fold f e v`, `f` must return the type of its first argument, and that type cannot depend on values', e.span)
            self.accepts(self.infer(a[1], ctx), params[0][1], ctx, a[1], code='E-COND', where=' (the initial value in `fold`)')
            if Sx.type_vars(params[1][1]):
                raise Problem('E-FRAGMENT', 'in `fold f e v`, the second parameter of `f` cannot depend on the first', e.span)
            self.pointwise(params[1][1], shape, ctx, a[2], ' (an element, to be passed as argument 2 of `%s` in `fold`)' % Sx.show(a[0]))
            return rho
        if name == 'tabulate':
            params, rho = self.function_params(a[1], 1, 'tabulate', e, ctx)
            self.check(a[0], Sx.INT, ctx)
            need = mk('≤', Sx.IntLit(0, Sx.ZERO_SPAN), a[0])
            self.obligation(ctx, need, a[0].span, 'E-COND', Sx.show(need),
                            '`tabulate` needs a length that is not negative, and that does not follow from what is known here.', None)
            if Sx.type_vars(rho):
                raise Problem('E-FRAGMENT', 'the result type of `%s` depends on the index, so the element type of `tabulate` cannot be stated' % Sx.show(a[1]), e.span)
            j = Sx.fresh('j', self.names | set(ctx.types))
            types = dict(ctx.types)
            types[j] = Sx.INT
            bounds = [mk('≤', Sx.IntLit(0, Sx.ZERO_SPAN), named(j)), mk('<', named(j), a[0])]
            self.accepts(Sx.INT, params[0][1], Ctx(types, ctx.hyps + bounds, ctx.defs), named(j), code='E-COND',
                         where=' (an index, to be passed to `%s` in `tabulate`)' % Sx.show(a[1]))
            return Sx.TyVec(a[0], rho)
        if name == 'slice':
            shape = self.vector_arg(a[0], 'the first argument of `slice`', ctx)
            self.check(a[1], Sx.INT, ctx)
            self.check(a[2], Sx.INT, ctx)
            need = conj([mk('≤', Sx.IntLit(0, Sx.ZERO_SPAN), a[1]), mk('≤', a[1], a[2]), mk('≤', a[2], shape.n)])
            self.obligation(ctx, need, e.span, 'E-COND', Sx.show(need),
                            '`%s` needs `0 ≤ lo ≤ hi ≤ %s`, and that does not follow from what is known here.' % (Sx.show(e), Sx.show(shape.n)), None)
            return Sx.TyVec(a[2] if is_zero(a[1]) else Sx.Bin('−', a[2], a[1], Sx.ZERO_SPAN), shape.elem)
        u, v = self.vector_arg(a[0], 'the first argument of `concat`', ctx), self.vector_arg(a[1], 'the second argument of `concat`', ctx)
        if base(u.elem) is not base(v.elem):
            raise Problem('E-TYPE', '`concat` joins sequences of the same kind of element; `%s` holds %s and `%s` holds %s' % (
                Sx.show(a[0]), Sx.show_type(u.elem), Sx.show(a[1]), Sx.show_type(v.elem)), e.span)
        if Sx.show_type(u.elem) != Sx.show_type(v.elem):
            self.pointwise(u.elem, v, ctx, a[1], ' (an element of the second sequence, to join one of %s in `concat`)' % Sx.show_type(u.elem))
        return Sx.TyVec(mk('+', u.n, v.n), u.elem)

    def function_params(self, f: Sx.Expr, k: int, form: str, e: Sx.Expr, ctx: Ctx) -> Tuple[List[Tuple[Optional[str], Sx.Type]], Sx.Type]:
        """`f`, as a function of exactly `k` explicit parameters, with its result type."""
        if not isinstance(f, Sx.Var):
            raise Problem('E-TYPE', '`%s` must be given a named function, not a value' % form, e.span)
        if f.name in FORMS and f.name not in self.defined:
            raise Problem('E-TYPE', '`%s` is a form and cannot be passed to `%s`; name a function' % (f.name, form), e.span)
        if f.name not in self.sigs or (f.name not in self.defined and f.name != self.current):
            raise Problem('E-UNBOUND', 'nothing usable is named `%s`; a function used in `%s` must be defined before use' % (f.name, form), e.span)
        if f.name == self.current:
            raise Problem('E-ORDER', '`%s` cannot be used inside its own definition through `%s`: that would not be known to terminate' % (f.name, form), e.span)
        sig = self.sigs[f.name]
        if not isinstance(sig, Sx.TyFun):
            raise Problem('E-TYPE', '`%s` is a constant, not a function' % f.name, e.span)
        params, result = self.flatten(sig)
        if f.name in self.prims:
            params = params[dimensions(sig):]                    # a primitive's dimensions are not parameters one writes
        if len(params) != k:
            raise Problem('E-TYPE', '`%s` takes %d parameter(s); `%s` needs a function of %d' % (f.name, len(params), FORM_USE[form], k), e.span)
        return params, result

    def vector_arg(self, v: Sx.Expr, what: str, ctx: Ctx) -> Sx.TyVec:
        shape = base(self.infer(v, ctx))
        if not isinstance(shape, Sx.TyVec):
            raise Problem('E-TYPE', '%s must be a sequence; `%s` is %s' % (what, Sx.show(v), Sx.show_type(shape)), v.span)
        return shape

    def pointwise(self, tau: Sx.Type, shape: Sx.TyVec, ctx: Ctx, v: Sx.Expr, where: str, code: str = 'E-COND') -> None:
        """Every element of `v` is good where type `tau` is expected: each one for a literal, and for
        any other sequence one arbitrary element `v[j]`, with `0 ≤ j < #v` known."""
        if isinstance(v, Sx.VecLit):
            for x in v.elems:
                self.check(x, tau, ctx)
            return
        j = Sx.fresh('j', self.names | set(ctx.types))
        types = dict(ctx.types)
        types[j] = Sx.INT
        bounds = [mk('≤', Sx.IntLit(0, Sx.ZERO_SPAN), named(j)), mk('<', named(j), shape.n)]
        self.accepts(shape.elem, tau, Ctx(types, ctx.hyps + bounds, ctx.defs), Sx.Index(v, named(j), v.span), code, where)

    def check_termination(self, e: Sx.App, ctx: Ctx) -> None:
        # The parameters are those of the clause being checked (each clause names its own).
        pnames = self.clause_params
        if len(e.args) != len(pnames):
            return                                           # the arity mismatch is reported separately
        logic = Logic(self.consts, self.names, set(ctx.types), ctx.types, self.sigs)

        def smaller(i: int) -> Sx.Expr:
            arg, par = e.args[i], named(pnames[i])
            if logic.vec_of(arg) is not None or logic.vec_of(par) is not None:
                return mk('<', Sx.Un('#', arg, Sx.ZERO_SPAN), Sx.Un('#', par, Sx.ZERO_SPAN))   # a shorter sequence
            return mk('<', arg, par)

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
                      e.span, known=self.known(ctx), counterexample=info, walkthrough=self.walkthrough(candidates[-1], info, ctx.types),
                      advice='Change the arguments of the call, or add a `decreasing` line naming the parameter that shrinks.')
        elif status == 'unknown':
            self.diag('E-FRAGMENT', 'the checker cannot prove that this recursive call terminates: %s' % info, e.span)


def check_source(src: str) -> Report:
    """Kernel entry point: parse and check a program, after the standard prelude."""
    try:
        decls = Sx.parse_program(src)
    except (Sx.ParseError, Sx.LexError) as err:
        span = Sx.Span(err.line, err.col, err.line, err.col, 0, 0)          # type: ignore[attr-defined]
        report = Report([], [Diag('E-PARSE', 'the program cannot be read: %s' % err, span)], [], {}, {}, {}, {})
        report.diags[0].symbol = None  # type: ignore[attr-defined]
        return report
    return Checker(prelude() + decls).run()
