"""Code generation: a checked program as Python, or as PyTorch.

Not part of the kernel.  `emit` runs only on a program with no errors and no holes, so what it
translates is a program the kernel has accepted, and it translates it literally: one function per
definition, the clauses in order, every expression as it is written.  Nothing here decides whether a
program is right; a bug can give wrong code, never a wrong acceptance.

What comes out is a starting point, not tuned code.  The PyTorch backend maps each sequence to a
tensor and each primitive to its library call; the forms (`map`, `fold`, …) stay loops in Python.

The Python backend is checked against the interpreter by differential tests (tests/test_emit.py).
The PyTorch backend is checked only for being valid Python: PyTorch is not installed here.

Every function carries its equation: the definition as written, where it is in the program, and
what it needs, gives and trusts (the same card `aleth show` prints).  With `--checked` the code
also asserts those conditions where they apply, on entry and on return, so that an experiment
which feeds the code an input the proof excluded fails loudly instead of quietly.
"""
import keyword
import re
from typing import Dict, List, Optional, Tuple

from aleth import VERSION
from aleth import kernel as K
from aleth import show as Sh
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
_all, _bool, _isinstance = all, bool, isinstance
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


def _conforms(value, shape):
    """True when `value` is a nested list with exactly the lengths in `shape`."""
    if not shape:
        return not _isinstance(value, list)
    return (_isinstance(value, list) and _len(value) == shape[0]
            and _all(_conforms(x, shape[1:]) for x in value))


def _holds(pred, value, depth):
    """True when `pred` holds for each part of `value` that is `depth` levels down: 0 for the
    value itself, 1 for each element of a sequence, 2 for each element of each row."""
    if not depth:
        return _bool(pred(value))
    return _isinstance(value, list) and _all(_holds(pred, x, depth - 1) for x in value)
'''
RUNTIME = RUNTIME_HEADER + '\n\n' + RUNTIME_HELPERS                 # what the interpreter runs

TORCH_HEADER = 'import math\nimport torch\n\n_len, _range, _float = len, range, float\n_all, _bool, _isinstance, _tuple = all, bool, isinstance, tuple\n'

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


def _conforms(value, shape):
    """True when a tensor has exactly the lengths in `shape`."""
    return _tuple(value.shape) == _tuple(shape)


def _holds(pred, value, depth):
    """True when `pred` holds for every element of `value`.  `depth` is for nested lists in the Python backend."""
    return _bool(torch.all(pred(value)))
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
    return names | {'math', 'torch', '_r'}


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
    def __init__(self, report: K.Report, lang: str, source: Optional[str], text: Optional[str] = None,
                 checked: bool = False, digest: Optional[str] = None) -> None:
        self.report, self.lang, self.source = report, lang, source
        self.text, self.checked, self.digest = text, checked, digest
        self.torch = lang == 'torch'
        self.prims = TORCH_PRIMS if self.torch else PYTHON_PRIMS
        self.forms = FORMS[lang]
        self.used = reserved()
        self.names: Dict[str, str] = {}
        self.freshes = 0
        self.cards: Dict[str, dict] = {}
        self.lines = text.split('\n') if text is not None else None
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

    def card(self, name: str) -> dict:
        """What `aleth show` says about a definition (computed once)."""
        if name not in self.cards:
            self.cards[name] = Sh.card(self.report, name, self.lines)
        return self.cards[name]

    def fresh(self) -> str:
        """A name for the element a condition is stated about, distinct from every other."""
        self.freshes += 1
        return self.name('_x' if self.freshes == 1 else '_x%d' % self.freshes)     # reserved by `name`

    def conditions(self, tau: Sx.Type, var: str, what: str, indent: str) -> List[str]:
        """Statements that fail loudly when `var` is not of type `tau`: its shape, then every
        condition written on it or on its elements.  `what` names the value in the message."""
        shape: List[str] = []
        stated: List[Tuple[int, str, str]] = []
        t, depth = tau, 0
        while True:
            if isinstance(t, Sx.TyRefine):
                x = self.fresh()
                pred = Sx.subst(t.pred, t.name, Sx.Var(x, Sx.ZERO_SPAN), set())
                stated.append((depth, 'lambda %s: %s' % (x, self.ex(pred)), Sx.show(t.pred)))
                t = t.base
            elif isinstance(t, Sx.TyVec):
                shape.append(self.ex(t.n))
                depth += 1
                t = t.elem
            else:
                break
        out: List[str] = []
        if shape:
            out.append("%sassert _conforms(%s, (%s)), '%s must be of type %s'" % (
                indent, var, ', '.join(shape) + (',' if len(shape) == 1 else ''), what, Sx.show_type(tau)))
        for at, pred, text in stated:
            out.append("%sassert _holds(%s, %s, %d), '%s must satisfy %s'" % (indent, pred, var, at, what, text))
        return out

    def docstring(self, name: str) -> List[str]:
        """The definition's equation, its comment, where it is, and what it needs, gives and trusts."""
        c = self.card(name)
        lines = [e['text'] for e in c['equations']] or (['prim %s : %s' % (name, c['contract'])] if c['contract'] else [])
        facts: List[str] = []
        if self.source:
            facts.append('%s:%d' % (self.source, c['at']['line']))
        if c['needs']:
            facts.append('needs: ' + ', '.join(c['needs']))
        if c['gives']['type'] is not None:
            facts.append('gives: ' + c['gives']['type'] + ('' if c['gives']['condition'] is None
                                                           else ', where ' + c['gives']['condition']))
        if c['trusts']:
            facts.append('trusts: ' + ', '.join(c['trusts']))
        if c['assumed']:
            facts.append('trusted here (declared in this file): ' + ', '.join(c['assumed']))
        if c['comment']:
            lines += [''] + c['comment'].split('\n')
        if facts:
            lines += [''] + facts
        return self.quoted(lines, '    ')

    @staticmethod
    def quoted(lines: List[str], indent: str) -> List[str]:
        """`lines` as one string literal: a docstring when nothing in them needs escaping."""
        body = '\n'.join(lines)
        if '"' not in body and '\\' not in body:
            if '\n' not in body:
                return [indent + '"""' + body + '"""']
            parts = body.split('\n')
            return [indent + '"""' + parts[0]] + [indent + part if part else '' for part in parts[1:]] + [indent + '"""']
        # One string in parentheses, a literal a line: each escaped, the line ends kept.
        if len(lines) == 1:
            return [indent + '(' + repr(lines[0] + '\n') + ')']
        return ([indent + '(' + repr(lines[0] + '\n')]
                + [indent + ' ' + repr(line + '\n') for line in lines[1:-1]]
                + [indent + ' ' + repr(lines[-1] + '\n') + ')'])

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

    def clause(self, cl: Sx.Clause, result: Optional[Sx.Type] = None) -> List[str]:
        """The statements of one clause.  With `result`, the value is checked against the type
        the definition promises before it is returned."""
        inner = '    ' if cl.guard is None else '        '
        out = [] if cl.guard is None else ['    if %s:' % self.ex(cl.guard)]
        value = self.ex(cl.body)
        if result is None:
            return out + [inner + 'return %s' % value]
        out.append(inner + '_r = %s' % value)
        out += self.conditions(result, '_r', 'the result of `%s`' % cl.name, inner)
        return out + [inner + 'return _r']

    def program(self) -> str:
        if self.source:
            head = '# Generated by aleth %s from %s (%s backend%s). Real numbers are float64 here; the checker ' \
                   'proved the program over the real numbers.' % (
                       VERSION, self.source, self.lang, '; program ' + self.digest if self.digest else '')
        else:
            head = '# Generated by aleth %s (%s backend).' % (VERSION, self.lang)
        out: List[str] = []          # everything written
        code: List[str] = []         # the statements alone: a docstring may name a helper that is never called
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
            params, result = K.flatten(self.report.sigs[d.name]) if d.name in self.report.sigs else ([], None)
            if d.name in self.report.consts:
                line = '%s = %s' % (self.name(d.name), self.ex(group[0].body))
                c = self.card(d.name)
                where = '%s, line %d' % (self.source, c['at']['line']) if self.source else 'line %d' % c['at']['line']
                out += ['# %s (%s)' % (c['equations'][0]['text'] if c['equations'] else d.name, where)]
                out.append(line)
                code.append(line)
                if self.checked and result is not None:
                    checks = self.conditions(result, self.name(d.name), 'the constant `%s`' % d.name, '')
                    out += checks
                    code += checks
                out.append('')
                continue
            f = self.name(d.name)
            out.append('def %s(%s):' % (f, ', '.join(self.name(p) for p in group[0].params)))
            code.append(out[-1])
            out += self.docstring(d.name)
            stmts: List[str] = []
            if self.checked:
                for (pname, tau), py in zip(params, group[0].params):
                    stmts += self.conditions(tau, self.name(py), '`%s`: argument `%s`' % (d.name, py), '    ')
            for cl in group[:-1]:
                stmts += self.clause(cl, result if self.checked else None)
            if group[-1].guard is None:
                stmts += self.clause(group[-1], result if self.checked else None)
            else:
                # every input matches some clause (proved), so this line cannot be reached
                stmts += self.clause(group[-1], result if self.checked else None) + ["    raise _nomatch('%s')" % f]
            out += stmts
            code += stmts
            out += ['', '']
        header, helpers = RUNTIMES[self.lang]
        body = '\n'.join(out).rstrip('\n') + '\n'
        return head + '\n' + header.rstrip('\n') + '\n\n\n' + '\n\n\n'.join(needed(helpers, '\n'.join(code))) + '\n\n\n' + body


def emit(report: K.Report, lang: str = 'python', source: Optional[str] = None, text: Optional[str] = None,
         checked: bool = False, digest: Optional[str] = None) -> str:
    """Python (or PyTorch) code for a program the kernel has accepted.  `text` is the program as
    written, for the comments above the definitions; `checked` adds the assertions."""
    if lang not in LANGS:
        raise EmitError('E-EMIT', 'unknown backend `%s`; the backends are %s and %s' % (lang, LANGS[0], LANGS[1]))
    implemented(report, lang)
    return Emitter(report, lang, source, text, checked, digest).program()
