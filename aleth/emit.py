"""Code generation: a checked program as Python, or as PyTorch.

Not part of the kernel.  `emit` runs only on a program with no errors and no holes, so what it
translates is a program the kernel has accepted, and it translates it literally: one function per
definition, the clauses in order, every expression as it is written.  Nothing here decides whether a
program is right; a bug can give wrong code, never a wrong acceptance.

What comes out is a starting point, not tuned code.  The PyTorch backend maps each sequence to a
tensor and each primitive to its library call; the forms (`map`, `fold`, …) stay loops in Python.

The Python backend is checked against the interpreter by differential tests (tests/test_emit.py).
The PyTorch backend is checked only for being valid Python: PyTorch is not installed here.
"""
import keyword
import re
from typing import Dict, List, Optional, Tuple

from aleth import VERSION
from aleth import kernel as K
from aleth import syntax as Sx

LANGS = ('python', 'torch')


class EmitError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


# The Python backend's runtime: a header binding what the helpers need from the builtins, then one
# block per helper.  The interpreter runs these very functions, so it and the emitted code cannot
# disagree about what a primitive computes.  The bindings come first because a program may name a
# function `sum` or `min`, and that must not reach in here.
RUNTIME_HEADER = '''\
import math

_sum, _min, _max, _abs, _float, _len, _zip, _range, _list, _floor = (
    sum, min, max, abs, float, len, zip, range, list, math.floor)
'''

RUNTIME_HELPERS = '''\
class _NoMatch(AssertionError):
    """No clause matches.  For a program with no errors the checker has proved this cannot happen."""


def _nomatch(name):
    raise _NoMatch('no clause of `%s` matches these arguments' % name)


def _div(a, b):
    """Quotient of integers with a non-negative remainder:  a = b·(a / b) + a mod b."""
    return (a - a % _abs(b)) // b


def _mod(a, b):
    return a % _abs(b)


def _dot(u, v):
    return _sum(x * y for x, y in _zip(u, v))


def _norm(v):
    return math.sqrt(_dot(v, v))


def _rsqrt(x):
    return 1.0 / math.sqrt(x)


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _relu(x):
    return x if x > 0.0 else 0.0


def _round(x):
    return _floor(x + 0.5)


def _vscale(c, v):
    return [c * x for x in v]


def _vadd(u, v):
    return [a + b for a, b in _zip(u, v)]


def _matmul(a, b):
    columns = _list(_zip(*b))
    return [[_dot(row, col) for col in columns] for row in a]


def _mvmul(a, v):
    return [_dot(row, v) for row in a]


def _madd(a, b):
    return [_vadd(x, y) for x, y in _zip(a, b)]


def _mscale(c, a):
    return [_vscale(c, row) for row in a]


def _transpose(a):
    return [_list(row) for row in _zip(*a)]


def _softmax(v):
    top = _max(v)                                         # shifted, so that exp never overflows
    e = [math.exp(x - top) for x in v]
    total = _sum(e)
    return [x / total for x in e]


def _msoftmax(a):
    return [_softmax(row) for row in a]


def _map(f, v):
    return [f(x) for x in v]


def _zipWith(f, u, v):
    return [f(a, b) for a, b in _zip(u, v)]


def _fold(f, e, v):
    acc = e
    for x in v:
        acc = f(acc, x)
    return acc


def _tabulate(f, n):
    return [f(i) for i in _range(n)]
'''
RUNTIME = RUNTIME_HEADER + '\n\n' + RUNTIME_HELPERS                 # what the interpreter runs

TORCH_HEADER = 'import math\nimport torch\n\n_len, _range, _float = len, range, float\n'

TORCH_HELPERS = '''\
class _NoMatch(AssertionError):
    """No clause matches.  For a program with no errors the checker has proved this cannot happen."""


def _nomatch(name):
    raise _NoMatch('no clause of `%s` matches these arguments' % name)


def _div(a, b):
    """Quotient of integers with a non-negative remainder:  a = b·(a / b) + a mod b."""
    return (a - a % abs(b)) // b


def _mod(a, b):
    return a % abs(b)


def _vec(values):
    return torch.tensor(values, dtype=torch.float32)


def _round(x):
    return int(math.floor(x + 0.5))


def _sum(v):
    return v.sum()


def _min(v):
    return v.min()


def _max(v):
    return v.max()


def _dot(u, v):
    return (u * v).sum()


def _norm(v):
    return v.norm()


def _vscale(c, v):
    return v * c


def _vadd(u, v):
    return u + v


def _matmul(a, b):
    return a @ b


def _mscale(c, a):
    return a * c


def _transpose(a):
    return a.transpose(0, 1)


def _softmax(v):
    return torch.softmax(v, dim=-1)


def _map(f, v):
    return torch.stack([f(v[i]) for i in _range(v.shape[0])])


def _zipWith(f, u, v):
    return torch.stack([f(u[i], v[i]) for i in _range(u.shape[0])])


def _fold(f, e, v):
    acc = e
    for i in _range(v.shape[0]):
        acc = f(acc, v[i])
    return acc


def _tabulate(f, n):
    return torch.stack([f(i) for i in _range(n)])
'''

# How each primitive is written as a callable, `{}` for its arguments.  The same text serves for a
# call and for the primitive used as a value, as in `map relu v`.
PYTHON_PRIMS = {
    'abs': '_abs({})', 'exp': 'math.exp({})', 'log': 'math.log({})', 'sqrt': 'math.sqrt({})',
    'rsqrt': '_rsqrt({})', 'sigmoid': '_sigmoid({})', 'tanh': 'math.tanh({})', 'relu': '_relu({})',
    'toReal': '_float({})', 'toRealPos': '_float({})', 'round': '_round({})',
    'sum': '_sum({})', 'min': '_min({})', 'max': '_max({})', 'dot': '_dot({})', 'norm': '_norm({})',
    'vscale': '_vscale({})', 'vadd': '_vadd({})', 'matmul': '_matmul({})', 'mvmul': '_mvmul({})',
    'madd': '_madd({})', 'mscale': '_mscale({})', 'transpose': '_transpose({})',
    'softmax': '_softmax({})', 'msoftmax': '_msoftmax({})',
}
TORCH_PRIMS = {
    'abs': 'torch.abs({})', 'exp': 'torch.exp({})', 'log': 'torch.log({})', 'sqrt': 'torch.sqrt({})',
    'rsqrt': 'torch.rsqrt({})', 'sigmoid': 'torch.sigmoid({})', 'tanh': 'torch.tanh({})', 'relu': 'torch.relu({})',
    'toReal': '_float({})', 'toRealPos': '_float({})', 'round': '_round({})',
    'sum': '_sum({})', 'min': '_min({})', 'max': '_max({})', 'dot': '_dot({})', 'norm': '_norm({})',
    'vscale': '_vscale({})', 'vadd': '_vadd({})', 'matmul': '_matmul({})', 'mvmul': '_matmul({})',
    'madd': '_vadd({})', 'mscale': '_mscale({})', 'transpose': '_transpose({})',
    'softmax': '_softmax({})', 'msoftmax': '_softmax({})',
}
# The forms, other than `slice` (an index range in both backends).  `tabulate` takes its length first.
FORMS = {
    'python': {'map': '_map({0}, {1})', 'zipWith': '_zipWith({0}, {1}, {2})', 'fold': '_fold({0}, {1}, {2})',
               'tabulate': '_tabulate({1}, {0})', 'concat': '({0} + {1})'},
    'torch': {'map': '_map({0}, {1})', 'zipWith': '_zipWith({0}, {1}, {2})', 'fold': '_fold({0}, {1}, {2})',
              'tabulate': '_tabulate({1}, {0})', 'concat': 'torch.cat([{0}, {1}])'},
}
ARITH = {'+': '+', '−': '-', '·': '*'}
COMPARE = {'=': '==', '≠': '!=', '<': '<', '≤': '<=', '>': '>', '≥': '>='}
LOGIC = {'∧': '(%s and %s)', '∨': '(%s or %s)', '→': '(not %s or %s)', '↔': '(%s == %s)'}


RUNTIMES = {'python': (RUNTIME_HEADER, RUNTIME_HELPERS), 'torch': (TORCH_HEADER, TORCH_HELPERS)}


def helper_blocks(helpers: str) -> List[Tuple[str, str]]:
    """(name, text) for each block of a runtime's helpers."""
    blocks = [b.strip('\n') for b in helpers.strip('\n').split('\n\n\n')]
    return [(re.match(r'(?:class|def) (\w+)', b).group(1), b) for b in blocks]


def reserved() -> set:
    """Every name a runtime binds or defines, so that a program's own names can be kept apart."""
    names: set = set()
    for header, helpers in RUNTIMES.values():
        names |= set(re.findall(r'\b(_\w+)\b', header))
        names |= {name for name, _ in helper_blocks(helpers)}
    return names | {'math', 'torch'}


def needed(helpers: str, code: str) -> List[str]:
    """The blocks a piece of code uses, with the blocks those use in turn, in their original order."""
    blocks = helper_blocks(helpers)
    wanted = set(re.findall(r'\b(_\w+)\b', code))
    while True:
        more = wanted | {n for n, text in blocks if n in wanted for n in re.findall(r'\b(_\w+)\b', text)}
        if more == wanted:
            break
        wanted = more
    return [text for name, text in blocks if name in wanted]


def implemented(report: K.Report, lang: str) -> None:
    """Refuse a program that uses a primitive this backend has no implementation of."""
    table = PYTHON_PRIMS if lang == 'python' else TORCH_PRIMS
    for d in report.decls:
        exprs = [d.body] if isinstance(d, Sx.Clause) else []
        if isinstance(d, Sx.Clause) and d.guard is not None:
            exprs.append(d.guard)
        for expr in exprs:
            for part in Sx.walk(expr):
                if isinstance(part, Sx.App) and isinstance(part.head, Sx.Var):
                    name = part.head.name
                    if name in report.prims and name not in report.functions and name not in table:
                        raise EmitError('E-EMIT', 'the primitive `%s` is only a contract declared in this file; the %s backend '
                                                  'has no implementation of it. Define it by clauses instead.' % (name, lang))


class Emitter:
    def __init__(self, report: K.Report, lang: str, source: Optional[str]) -> None:
        self.report, self.lang, self.source = report, lang, source
        self.torch = lang == 'torch'
        self.prims = TORCH_PRIMS if self.torch else PYTHON_PRIMS
        self.forms = FORMS[lang]
        self.used = reserved()
        self.names: Dict[str, str] = {}
        self.logic = K.Logic({}, set(), set(), {}, report.sigs)   # only for `sort_of`

    def name(self, n: str) -> str:
        """A Python identifier for an Aleth name.  Most names are their own; the rest are spelled
        `x_` (for a mark such as `x′`), and a clash with the runtime or a keyword gets a suffix."""
        if n not in self.names:
            p = ''.join(c if (c.isalnum() or c == '_') else '_' for c in n)
            if not p.isidentifier() or keyword.iskeyword(p) or p in ('None', 'True', 'False'):
                p = '_u' + n.encode('utf-8').hex()
            while p in self.used:
                p += '_'
            self.used.add(p)
            self.names[n] = p
        return self.names[n]

    def sort(self, e: Sx.Expr) -> Optional[Sx.Type]:
        return K.base(e.ty) if getattr(e, 'ty', None) is not None else K.Logic._b(self.logic.sort_of(e))

    def ex(self, e: Sx.Expr) -> str:
        """One expression as Python, parenthesised wherever it is compound."""
        if isinstance(e, Sx.IntLit):
            return repr(e.n)
        if isinstance(e, Sx.RealLit):
            return repr(e.value)
        if isinstance(e, Sx.BoolLit):
            return 'True' if e.b else 'False'
        if isinstance(e, Sx.StrLit):
            return repr(e.s)
        if isinstance(e, Sx.Var):
            if e.name in self.report.prims and e.name not in self.report.functions:
                return self.prims[e.name].replace('({})', '')  # a primitive used as a value, as in `map relu v`
            return self.name(e.name)
        if isinstance(e, Sx.Ann):
            return self.ex(e.expr)
        if isinstance(e, Sx.Un):
            if e.op == '¬':
                return '(not %s)' % self.ex(e.expr)
            if e.op == '#':
                return '_len(%s)' % self.ex(e.expr)
            return '(-%s)' % self.ex(e.expr)
        if isinstance(e, Sx.VecLit):
            items = ', '.join(self.ex(x) for x in e.elems)
            return '_vec([%s])' % items if self.torch else '[%s]' % items
        if isinstance(e, Sx.Index):
            return '%s[%s]' % (self.ex(e.vec), self.ex(e.idx))
        if isinstance(e, Sx.If):
            # Python's conditional expression evaluates a branch only when its condition holds
            parts = ['%s if %s else' % (self.ex(body), self.ex(cond)) for cond, body in e.branches]
            return '(%s %s)' % (' '.join(parts), self.ex(e.else_body))
        if isinstance(e, Sx.Let):
            return '(lambda %s: %s)(%s)' % (self.name(e.name), self.ex(e.body), self.ex(e.value))
        if isinstance(e, Sx.Bin):
            a, b = self.ex(e.left), self.ex(e.right)
            op = e.op
            if op in ARITH:
                return '(%s %s %s)' % (a, ARITH[op], b)
            if op == '/':
                return '_div(%s, %s)' % (a, b) if self.sort(e) is Sx.INT else '(%s / %s)' % (a, b)
            if op == 'mod':
                return '_mod(%s, %s)' % (a, b)
            if op in K.CMP_OPS:
                return '(%s %s %s)' % (a, COMPARE[op], b)
            return LOGIC[op] % (a, b)                    # `and` and `or` stop early, as the checker assumes
        if isinstance(e, Sx.App):
            if not isinstance(e.head, Sx.Var):
                raise EmitError('E-EMIT', 'only named functions can be called')
            name = e.head.name
            args = [self.ex(a) for a in e.args]
            if name in K.FORMS and name not in self.report.functions:
                if name == 'slice':
                    return '%s[%s:%s]' % (args[0], args[1], args[2])
                return self.forms[name].format(*args)
            if name in self.report.prims and name not in self.report.functions:
                if name not in self.prims:
                    raise EmitError('E-EMIT', 'the %s backend has no implementation of the primitive `%s`' % (self.lang, name))
                return self.prims[name].format(', '.join(args))
            return '%s(%s)' % (self.name(name), ', '.join(args))
        raise EmitError('E-EMIT', 'cannot translate `%s`' % Sx.show(e))

    def clause(self, cl: Sx.Clause) -> List[str]:
        if cl.guard is None:
            return ['    return %s' % self.ex(cl.body)]
        return ['    if %s:' % self.ex(cl.guard), '        return %s' % self.ex(cl.body)]

    def program(self) -> str:
        if self.source:
            head = '# Generated by aleth %s from %s (%s backend). Real numbers are float64 here; the checker ' \
                   'proved the program over the real numbers.' % (VERSION, self.source, self.lang)
        else:
            head = '# Generated by aleth %s (%s backend).' % (VERSION, self.lang)
        out: List[str] = []
        decls = [d for d in self.report.decls if not (isinstance(d, Sx.Prim) and d.name in K.PRELUDE_NAMES)]
        i = 0
        while i < len(decls):
            d = decls[i]
            if not isinstance(d, Sx.Clause):
                i += 1
                continue
            group = [d]
            i += 1
            while i < len(decls) and isinstance(decls[i], Sx.Clause) and decls[i].name == d.name:
                group.append(decls[i])
                i += 1
            while i < len(decls) and isinstance(decls[i], Sx.Measure):
                i += 1
            if d.name in self.report.consts:
                out += ['%s = %s' % (self.name(d.name), self.ex(group[0].body)), '']
                continue
            f = self.name(d.name)
            out.append('def %s(%s):' % (f, ', '.join(self.name(p) for p in group[0].params)))
            for cl in group[:-1]:
                out += self.clause(cl)
            if group[-1].guard is None:
                out += self.clause(group[-1])
            else:
                # every input matches some clause (proved), so this line cannot be reached
                out += self.clause(group[-1]) + ["    raise _nomatch('%s')" % f]
            out += ['', '']
        header, helpers = RUNTIMES[self.lang]
        body = '\n'.join(out).rstrip('\n') + '\n'
        return head + '\n' + header.rstrip('\n') + '\n\n\n' + '\n\n\n'.join(needed(helpers, body)) + '\n\n\n' + body


def emit(report: K.Report, lang: str = 'python', source: Optional[str] = None) -> str:
    """Python (or PyTorch) code for a program the kernel has accepted."""
    if lang not in LANGS:
        raise EmitError('E-EMIT', 'unknown backend `%s`; the backends are %s and %s' % (lang, LANGS[0], LANGS[1]))
    implemented(report, lang)
    return Emitter(report, lang, source).program()
