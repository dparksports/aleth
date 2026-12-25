"""Surface syntax of Aleth: lexer, parser and canonical printer.

Notation
    n : τ             has type                  f x ≔ e            is defined as
    (x : τ) → σ       function type             f x | g ≔ e         … with guard g (first match wins)
    {x : τ | P}       values of τ satisfying P  ?h                 a hole: not written yet
    Vec n τ           a sequence of n elements   ⟨1, 2, 3⟩          a sequence literal
    v[i], #v          element i, the length      ℝ                  real numbers (0.5)
    prim f : τ        a primitive: a trusted contract, implemented by the backend
    ∀ of the logic    ∧ ∨ ¬ → ↔   = ≠ < ≤ > ≥   + − ·   / mod

ASCII spellings are accepted everywhere and printed in canonical (symbol) form, so
every program has exactly one canonical spelling:  :=  ->  /\  \/  ~  !=  <=  >=
-  *  and so on, plus the words  and or not true false int bool text real iff implies.

Declarations are line based.  An expression may span lines only inside brackets.
A `decreasing` line after a function's clauses names its termination measure.
"""
from typing import Dict, Iterator, List, Optional, Set, Tuple

# ------------------------------------------------------------------- AST


class Span:
    __slots__ = ('line', 'col', 'end_line', 'end_col', 'start', 'end')

    def __init__(self, line: int, col: int, end_line: int, end_col: int, start: int, end: int) -> None:
        self.line, self.col, self.end_line, self.end_col, self.start, self.end = line, col, end_line, end_col, start, end

    def as_dict(self) -> Dict[str, int]:
        return {'line': self.line, 'col': self.col, 'end_line': self.end_line, 'end_col': self.end_col}


class Expr:
    # `ty` is the type the checker inferred for this node (None until checked); the code generator uses it.
    __slots__ = ('span', 'ty')

    def _init(self, span: Span) -> None:
        self.span, self.ty = span, None


class IntLit(Expr):
    __slots__ = ('n',)

    def __init__(self, n: int, span: Span) -> None:
        self._init(span)
        self.n = n


class RealLit(Expr):
    __slots__ = ('value', 'text')

    def __init__(self, value: float, text: str, span: Span) -> None:
        self._init(span)
        self.value, self.text = value, text


class BoolLit(Expr):
    __slots__ = ('b',)

    def __init__(self, b: bool, span: Span) -> None:
        self._init(span)
        self.b = b


class StrLit(Expr):
    __slots__ = ('s',)

    def __init__(self, s: str, span: Span) -> None:
        self._init(span)
        self.s = s


class Var(Expr):
    __slots__ = ('name',)

    def __init__(self, name: str, span: Span) -> None:
        self._init(span)
        self.name = name


class Hole(Expr):
    __slots__ = ('name',)

    def __init__(self, name: str, span: Span) -> None:
        self._init(span)
        self.name = name


class Ann(Expr):
    __slots__ = ('expr', 'type')

    def __init__(self, expr: Expr, type, span: Span) -> None:
        self._init(span)
        self.expr, self.type = expr, type


class Un(Expr):
    """`−x`, `¬p`, or `#v` (the length of a sequence)."""
    __slots__ = ('op', 'expr')

    def __init__(self, op: str, expr: Expr, span: Span) -> None:
        self._init(span)
        self.op, self.expr = op, expr


class Bin(Expr):
    __slots__ = ('op', 'left', 'right')

    def __init__(self, op: str, left: Expr, right: Expr, span: Span) -> None:
        self._init(span)
        self.op, self.left, self.right = op, left, right


class VecLit(Expr):
    __slots__ = ('elems',)

    def __init__(self, elems: List[Expr], span: Span) -> None:
        self._init(span)
        self.elems = elems


class Index(Expr):
    """`v[i]`: element i of a sequence.  Indices start at 0."""
    __slots__ = ('vec', 'idx')

    def __init__(self, vec: Expr, idx: Expr, span: Span) -> None:
        self._init(span)
        self.vec, self.idx = vec, idx


class If(Expr):
    __slots__ = ('branches', 'else_body')

    def __init__(self, branches: List[Tuple[Expr, Expr]], else_body: Expr, span: Span) -> None:
        self._init(span)
        self.branches, self.else_body = branches, else_body


class Let(Expr):
    __slots__ = ('name', 'value', 'body')

    def __init__(self, name: str, value: Expr, body: Expr, span: Span) -> None:
        self._init(span)
        self.name, self.value, self.body = name, value, body


class App(Expr):
    __slots__ = ('head', 'args')

    def __init__(self, head: Expr, args: List[Expr], span: Span) -> None:
        self._init(span)
        self.head, self.args = head, args


class Type:
    __slots__ = ()


class TyBase(Type):
    __slots__ = ('name',)

    def __init__(self, name: str) -> None:
        self.name = name


INT = TyBase('ℤ')
BOOL = TyBase('𝔹')
STR = TyBase('𝕊')
REAL = TyBase('ℝ')
BASES = {'ℤ': INT, '𝔹': BOOL, '𝕊': STR, 'ℝ': REAL}


class TyFun(Type):
    __slots__ = ('param', 'ptype', 'rtype')

    def __init__(self, param: Optional[str], ptype: Type, rtype: Type) -> None:
        self.param, self.ptype, self.rtype = param, ptype, rtype


class TyRefine(Type):
    __slots__ = ('name', 'base', 'pred')

    def __init__(self, name: str, base: Type, pred: Expr) -> None:
        self.name, self.base, self.pred = name, base, pred


class TyVec(Type):
    """A sequence of `n` elements, each of type `elem`.  A refinement on `elem` holds for every element."""
    __slots__ = ('n', 'elem')

    def __init__(self, n: Expr, elem: Type) -> None:
        self.n, self.elem = n, elem


class Decl:
    __slots__ = ('span',)


class Sig(Decl):
    __slots__ = ('name', 'type')

    def __init__(self, name: str, type: Type, span: Span) -> None:
        self.name, self.type, self.span = name, type, span


class Prim(Decl):
    """A primitive: its contract is trusted, and the backend supplies the implementation."""
    __slots__ = ('name', 'type')

    def __init__(self, name: str, type: Type, span: Span) -> None:
        self.name, self.type, self.span = name, type, span


class Clause(Decl):
    __slots__ = ('name', 'params', 'guard', 'body')

    def __init__(self, name: str, params: List[str], guard: Optional[Expr], body: Expr, span: Span) -> None:
        self.name, self.params, self.guard, self.body, self.span = name, params, guard, body, span


class Measure(Decl):
    __slots__ = ('names',)

    def __init__(self, names: List[str], span: Span) -> None:
        self.names, self.span = names, span


# ------------------------------------------------------------------- lexer

KEYWORDS = {'if', 'then', 'elif', 'else', 'let', 'in', 'decreasing', 'prim', 'Vec'}
WORD_OPS = {
    'true': '⊤', 'false': '⊥', 'and': '∧', 'or': '∨', 'not': '¬', 'mod': 'mod',
    'int': 'ℤ', 'bool': '𝔹', 'text': '𝕊', 'str': '𝕊', 'real': 'ℝ', 'iff': '↔', 'implies': '→',
}
OPENERS, CLOSERS = '({[⟨', ')}]⟩'
_SYMBOL_TEXT = [
    (':=', '≔'), ('->', '→'), ('=>', '→'), ('/\\', '∧'), ('\\/', '∨'), ('<=>', '↔'),
    ('!=', '≠'), ('=/=', '≠'), ('==', '='), ('<=', '≤'), ('>=', '≥'),
    ('≔', '≔'), ('→', '→'), ('∧', '∧'), ('∨', '∨'), ('↔', '↔'), ('¬', '¬'), ('≠', '≠'),
    ('≤', '≤'), ('≥', '≥'), ('−', '−'), ('·', '·'), ('×', '·'), ('~', '¬'),
    (':', ':'), ('=', '='), ('<', '<'), ('>', '>'), ('+', '+'), ('-', '−'), ('*', '·'),
    ('/', '/'), ('(', '('), (')', ')'), ('{', '{'), ('}', '}'), ('|', '|'), (',', ','), (';', 'nl'),
    ('[', '['), (']', ']'), ('⟨', '⟨'), ('⟩', '⟩'), ('#', '#'),
    ('⊤', '⊤'), ('⊥', '⊥'), ('ℤ', 'ℤ'), ('𝔹', '𝔹'), ('𝕊', '𝕊'), ('ℝ', 'ℝ'),
]
SYMBOLS = sorted(_SYMBOL_TEXT, key=lambda pair: -len(pair[0]))
DIGITS = '0123456789'


class Tok:
    __slots__ = ('kind', 'text', 'line', 'col', 'ecol', 'start', 'end')

    def __init__(self, kind: str, text: str, line: int, col: int, ecol: int, start: int, end: int) -> None:
        self.kind, self.text, self.line, self.col, self.ecol, self.start, self.end = kind, text, line, col, ecol, start, end

    def where(self) -> str:
        return 'line %d, column %d' % (self.line, self.col)


class LexError(Exception):
    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.line, self.col = line, col


def _ident_start(ch: str) -> bool:
    # Unicode files ℤ, ℝ, 𝔹 and 𝕊 under letters; they are reserved for the base types.
    return (ch.isalpha() or ch == '_') and ch not in BASES


def _ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_'′"


def tokenize(src: str) -> List[Tok]:
    toks: List[Tok] = []
    i, n, line, col, depth = 0, len(src), 1, 1, 0

    def emit(kind: str, text: str, start: int, end: int, ecol: int) -> None:
        toks.append(Tok(kind, text, line, col, ecol, start, end))

    while i < n:
        ch = src[i]
        start = i
        if ch == '\n':
            i, line, col = i + 1, line + 1, 1
            if depth == 0 and toks and toks[-1].kind != 'nl':
                toks.append(Tok('nl', '\\n', line - 1, 1, 1, start, i))
            continue
        if ch in ' \t\r\f\v':
            i, col = i + 1, col + 1
            continue
        if src.startswith('--', i):                      # comment to end of line
            j = src.find('\n', i)
            col += (j if j >= 0 else n) - i
            i = j if j >= 0 else n
            continue
        matched = False
        for text, canon in SYMBOLS:
            if not src.startswith(text, i):
                continue
            matched = True
            if canon in OPENERS:
                depth += 1
            elif canon in CLOSERS:
                depth = max(0, depth - 1)
            if canon == 'nl':                             # `;` separates declarations
                if depth == 0 and toks and toks[-1].kind != 'nl':
                    emit('nl', ';', start, i + 1, col + 1)
            else:
                emit('op', canon, start, i + len(text), col + len(text))
            col, i = col + len(text), i + len(text)
            break
        if matched:
            continue
        if _ident_start(ch):
            j = i + 1
            while j < n and _ident_char(src[j]):
                j += 1
            word = src[i:j]
            if word in KEYWORDS:
                kind, text = 'kw', word
            elif word in WORD_OPS:
                kind, text = 'op', WORD_OPS[word]
            else:
                kind, text = 'ident', word
            emit(kind, text, start, j, col + j - i)
            col, i = col + j - i, j
            continue
        if ch in DIGITS:
            j = i
            while j < n and src[j] in DIGITS:
                j += 1
            if j < n and src[j] == '.' and j + 1 < n and src[j + 1] in DIGITS:
                j += 1                                   # a real literal: digits, a dot, digits
                while j < n and src[j] in DIGITS:
                    j += 1
            emit('num', src[i:j], start, j, col + j - i)
            col, i = col + j - i, j
            continue
        if ch == '"':
            j = i + 1
            while j < n and src[j] not in '"\n':
                j += 2 if src[j] == '\\' else 1
            if j >= n or src[j] != '"':
                raise LexError('unterminated text literal', line, col)
            emit('str', src[i + 1:j].replace('\\"', '"'), start, j + 1, col + j + 1 - i)
            col, i = col + j + 1 - i, j + 1
            continue
        if ch == '?':
            j = i + 1
            while j < n and _ident_char(src[j]):
                j += 1
            emit('hole', src[i + 1:j], start, j, col + j - i)
            col, i = col + j - i, j
            continue
        raise LexError('unexpected character %r' % ch, line, col)
    if toks and toks[-1].kind != 'nl':
        toks.append(Tok('nl', '\\n', line, col, col, n, n))
    toks.append(Tok('eof', '', line, col, col, n, n))
    return toks


# ------------------------------------------------------------------- parser


class ParseError(Exception):
    def __init__(self, message: str, tok: Tok) -> None:
        super().__init__('%s at %s' % (message, tok.where()))
        self.message, self.line, self.col = message, tok.line, tok.col


CMP = ('=', '≠', '<', '≤', '>', '≥')
ATOM_OPS = ('(', '⊤', '⊥', '⟨')


class Parser:
    def __init__(self, toks: List[Tok]) -> None:
        self.toks = toks
        self.i = 0
        self.anon = 0

    def peek(self, k: int = 0) -> Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def next(self) -> Tok:
        t = self.toks[self.i]
        if t.kind != 'eof':
            self.i += 1
        return t

    def at(self, kind: str, text: Optional[str] = None) -> bool:
        t = self.peek()
        return t.kind == kind and (text is None or t.text == text)

    def accept(self, kind: str, text: Optional[str] = None) -> Optional[Tok]:
        return self.next() if self.at(kind, text) else None

    def expect(self, kind: str, text: Optional[str] = None) -> Tok:
        if not self.at(kind, text):
            found = self.peek()
            raise ParseError('expected %s, found %s' % (text or kind, found.text or found.kind), found)
        return self.next()

    def span(self, start: Tok) -> Span:
        last = self.toks[self.i - 1] if self.i > 0 else start
        return Span(start.line, start.col, last.line, last.ecol, start.start, last.end)

    def end_of_line(self) -> None:
        if not (self.at('nl') or self.at('eof')):
            raise ParseError('expected the end of the declaration', self.peek())
        while self.at('nl'):
            self.next()

    # -- declarations

    def program(self) -> List[Decl]:
        decls: List[Decl] = []
        while self.at('nl'):
            self.next()
        while not self.at('eof'):
            decls.append(self.decl())
            self.end_of_line()
            if self.at('kw', 'decreasing') and isinstance(decls[-1], Clause):
                decls.append(self.measure())
                self.end_of_line()
        return decls

    def decl(self) -> Decl:
        if self.at('kw', 'prim'):
            start = self.next()
            name = self.expect('ident')
            self.expect('op', ':')
            return Prim(name.text, self.parse_type(), self.span(start))
        name = self.expect('ident')
        if self.accept('op', ':'):
            return Sig(name.text, self.parse_type(), self.span(name))
        params: List[str] = []
        while self.at('ident'):
            params.append(self.next().text)
        guard = None
        if self.accept('op', '|'):
            guard = self.parse_expr()
        self.expect('op', '≔')
        body = self.parse_expr()
        return Clause(name.text, params, guard, body, self.span(name))

    def measure(self) -> Measure:
        start = self.expect('kw', 'decreasing')
        names = [self.expect('ident').text]
        while self.accept('op', ','):
            names.append(self.expect('ident').text)
        return Measure(names, self.span(start))

    # -- types

    def parse_type(self) -> Type:
        if self.at('op', '(') and self.peek(1).kind == 'ident' and self.peek(2).kind == 'op' and self.peek(2).text == ':':
            self.next()
            name = self.next().text
            self.next()
            base = self.parse_type_atom()
            ptype = base
            if self.accept('op', '|'):
                ptype = TyRefine(name, base, self.parse_expr())
            self.expect('op', ')')
            self.expect('op', '→')
            return TyFun(name, ptype, self.parse_type())
        t = self.parse_type_atom()
        if self.accept('op', '→'):
            return TyFun(None, t, self.parse_type())
        return t

    def parse_type_atom(self) -> Type:
        if self.at('op') and self.peek().text in BASES:
            return BASES[self.next().text]
        if self.at('kw', 'Vec'):
            self.next()
            n = self.parse_length()
            return TyVec(n, self.parse_type_atom())
        if self.accept('op', '{'):
            name = self.expect('ident').text
            self.expect('op', ':')
            base = self.parse_type_atom()
            self.expect('op', '|')
            pred = self.parse_expr()
            self.expect('op', '}')
            return TyRefine(name, base, pred)
        if self.accept('op', '('):
            t = self.parse_type()
            self.expect('op', ')')
            return t
        raise ParseError('expected a type (ℤ, ℝ, 𝔹, 𝕊, Vec n τ, a refinement {x : τ | P}, or a function type)', self.peek())

    def parse_length(self) -> Expr:
        """The length of a Vec type: a name, a literal, or an expression in parentheses."""
        if self.accept('op', '('):
            n = self.parse_expr()
            self.expect('op', ')')
            return n
        t = self.peek()
        if t.kind == 'num' and '.' not in t.text:
            self.next()
            return IntLit(int(t.text), self.span(t))
        if t.kind == 'ident':
            self.next()
            return Var(t.text, self.span(t))
        raise ParseError('expected the length of the Vec (a name, a number, or an expression in parentheses)', t)

    # -- expressions, lowest precedence first

    def parse_expr(self) -> Expr:
        return self.parse_iff()

    def parse_iff(self) -> Expr:
        left = self.parse_impl()
        if self.accept('op', '↔'):
            return Bin('↔', left, self.parse_iff(), self._join(left))
        return left

    def parse_impl(self) -> Expr:
        left = self.parse_or()
        if self.accept('op', '→'):
            return Bin('→', left, self.parse_impl(), self._join(left))
        return left

    def _join(self, left: Expr) -> Span:
        last = self.toks[self.i - 1]
        return Span(left.span.line, left.span.col, last.line, last.ecol, left.span.start, last.end)

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.accept('op', '∨'):
            left = Bin('∨', left, self.parse_and(), self._join(left))
        return left

    def parse_and(self) -> Expr:
        left = self.parse_not()
        while self.accept('op', '∧'):
            left = Bin('∧', left, self.parse_not(), self._join(left))
        return left

    def parse_not(self) -> Expr:
        if self.at('op', '¬'):
            start = self.next()
            e = self.parse_not()
            return Un('¬', e, self.span(start))
        return self.parse_cmp()

    def parse_cmp(self) -> Expr:
        # Comparisons chain the way they do on paper:  0 < n < 10  means  0 < n ∧ n < 10
        first = self.parse_add()
        chain = [first]
        ops: List[str] = []
        while self.at('op') and self.peek().text in CMP:
            ops.append(self.next().text)
            chain.append(self.parse_add())
        if not ops:
            return first
        result = Bin(ops[0], chain[0], chain[1], self._join(first))
        for k in range(1, len(ops)):
            result = Bin('∧', result, Bin(ops[k], chain[k], chain[k + 1], self._join(first)), self._join(first))
        return result

    def parse_add(self) -> Expr:
        left = self.parse_mul()
        while self.at('op') and self.peek().text in ('+', '−'):
            op = self.next().text
            left = Bin(op, left, self.parse_mul(), self._join(left))
        return left

    def parse_mul(self) -> Expr:
        left = self.parse_unary()
        while (self.at('op') and self.peek().text in ('·', '/')) or self.at('op', 'mod'):
            op = self.next().text
            left = Bin(op, left, self.parse_unary(), self._join(left))
        return left

    def parse_unary(self) -> Expr:
        if self.at('kw', 'if'):
            return self.parse_if()
        if self.at('kw', 'let'):
            return self.parse_let()
        if self.at('op', '−'):
            start = self.next()
            e = self.parse_unary()
            return Un('−', e, self.span(start))
        if self.at('op', '#'):
            start = self.next()
            e = self.parse_unary()
            return Un('#', e, self.span(start))
        return self.parse_app()

    def _starts_atom(self, k: int = 0) -> bool:
        t = self.peek(k)
        return t.kind in ('ident', 'num', 'str', 'hole') or (t.kind == 'op' and t.text in ATOM_OPS)

    def parse_app(self) -> Expr:
        head = self.parse_indexed()
        args: List[Expr] = []
        while self._starts_atom():
            args.append(self.parse_indexed())
        if not args:
            return head
        return App(head, args, Span(head.span.line, head.span.col, args[-1].span.end_line, args[-1].span.end_col,
                                    head.span.start, args[-1].span.end))

    def parse_indexed(self) -> Expr:
        """An atom, possibly followed by indices:  v[i], m[i][j]."""
        e = self.parse_atom()
        while self.at('op', '['):
            self.next()
            idx = self.parse_expr()
            self.expect('op', ']')
            e = Index(e, idx, Span(e.span.line, e.span.col, self.toks[self.i - 1].line, self.toks[self.i - 1].ecol,
                                   e.span.start, self.toks[self.i - 1].end))
        return e

    def parse_atom(self) -> Expr:
        t = self.peek()
        if t.kind == 'num':
            self.next()
            if '.' in t.text:
                return RealLit(float(t.text), t.text, self.span(t))
            return IntLit(int(t.text), self.span(t))
        if t.kind == 'str':
            self.next()
            return StrLit(t.text, self.span(t))
        if t.kind == 'hole':
            self.next()
            name = t.text
            if not name:                                    # an anonymous hole gets a stable generated name
                self.anon += 1
                name = '_%d' % self.anon
            return Hole(name, self.span(t))
        if t.kind == 'ident':
            self.next()
            return Var(t.text, self.span(t))
        if t.kind == 'op' and t.text in ('⊤', '⊥'):
            self.next()
            return BoolLit(t.text == '⊤', self.span(t))
        if t.kind == 'op' and t.text == '⟨':
            self.next()
            elems: List[Expr] = []
            while not self.at('op', '⟩'):
                elems.append(self.parse_expr())
                if not self.accept('op', ','):
                    break
            self.expect('op', '⟩')
            return VecLit(elems, self.span(t))
        if t.kind == 'op' and t.text == '(':
            self.next()
            e = self.parse_expr()
            if self.accept('op', ':'):
                ty = self.parse_type()
                self.expect('op', ')')
                return Ann(e, ty, self.span(t))
            self.expect('op', ')')
            return e
        raise ParseError('expected an expression, found %s' % (t.text or t.kind), t)

    def parse_if(self) -> Expr:
        start = self.expect('kw', 'if')
        branches: List[Tuple[Expr, Expr]] = []
        cond = self.parse_expr()
        self.expect('kw', 'then')
        branches.append((cond, self.parse_expr()))
        while self.accept('kw', 'elif'):
            cond = self.parse_expr()
            self.expect('kw', 'then')
            branches.append((cond, self.parse_expr()))
        self.expect('kw', 'else')
        else_body = self.parse_expr()
        return If(branches, else_body, self.span(start))

    def parse_let(self) -> Expr:
        start = self.expect('kw', 'let')
        name = self.expect('ident').text
        if not self.accept('op', '≔'):
            self.expect('op', '=')
        value = self.parse_expr()
        self.expect('kw', 'in')
        return Let(name, value, self.parse_expr(), self.span(start))


def parse_program(src: str) -> List[Decl]:
    return Parser(tokenize(src)).program()


def parse_expr(src: str) -> Expr:
    p = Parser(tokenize(src))
    e = p.parse_expr()
    p.end_of_line()
    if not p.at('eof'):
        raise ParseError('unexpected text after the expression', p.peek())
    return e


# ------------------------------------------------------------------- printer

PREC = {'↔': 1, '→': 2, '∨': 3, '∧': 4, '¬': 5, '=': 6, '≠': 6, '<': 6, '≤': 6, '>': 6, '≥': 6,
        '+': 7, '−': 7, '·': 8, 'mod': 8, '/': 8}
RIGHT_ASSOC = ('↔', '→')
_ATOMS = (IntLit, RealLit, BoolLit, StrLit, Var, Hole, Ann, Index, VecLit)


def _wrap(s: str, own: int, need: int) -> str:
    return '(' + s + ')' if own < need else s


def show(e: Expr, need: int = 0) -> str:
    """Canonical spelling of an expression."""
    if isinstance(e, IntLit):
        return _wrap(str(e.n), 12, need)
    if isinstance(e, RealLit):
        return _wrap(e.text, 12, need)
    if isinstance(e, BoolLit):
        return _wrap('⊤' if e.b else '⊥', 12, need)
    if isinstance(e, StrLit):
        return _wrap('"' + e.s.replace('"', '\\"') + '"', 12, need)
    if isinstance(e, (Var, Hole)):
        return _wrap(('?' if isinstance(e, Hole) else '') + e.name, 12, need)
    if isinstance(e, Ann):
        return _wrap('(%s : %s)' % (show(e.expr), show_type(e.type)), 12, need)
    if isinstance(e, VecLit):
        return _wrap('⟨%s⟩' % ', '.join(show(x) for x in e.elems), 12, need)
    if isinstance(e, Index):
        return _wrap('%s[%s]' % (show(e.vec, 11), show(e.idx)), 11, need)
    if isinstance(e, Un):
        if e.op == '¬':
            return _wrap('¬' + show(e.expr, 7), 5, need)        # ¬(a < b): the negation reaches the whole comparison
        return _wrap(e.op + show(e.expr, 10), 10, need)         # −x, #v
    if isinstance(e, Bin):
        p = PREC[e.op]
        right = e.op in RIGHT_ASSOC
        if e.op == '·':                                      # multiplication is written tight, as on paper
            return _wrap('%s·%s' % (show(e.left, p + (1 if right else 0)), show(e.right, p + (0 if right else 1))), p, need)
        return _wrap('%s %s %s' % (show(e.left, p + (1 if right else 0)), e.op, show(e.right, p + (0 if right else 1))), p, need)
    if isinstance(e, App):
        parts = [show(e.head, 11)]
        for a in e.args:
            parts.append(show(a, 11) if isinstance(a, _ATOMS) else '(' + show(a) + ')')
        return _wrap(' '.join(parts), 11, need)
    if isinstance(e, If):
        parts = ['if', show(e.branches[0][0]), 'then', show(e.branches[0][1])]
        for cond, body in e.branches[1:]:
            parts += ['elif', show(cond), 'then', show(body)]
        parts += ['else', show(e.else_body)]
        return _wrap(' '.join(parts), 0, need)
    if isinstance(e, Let):
        return _wrap('let %s ≔ %s in %s' % (e.name, show(e.value), show(e.body)), 0, need)
    raise TypeError('unknown expression %r' % (e,))


def show_type(t: Type, need: int = 0) -> str:
    """Canonical spelling of a type."""
    if isinstance(t, TyBase):
        return _wrap(t.name, 12, need)
    if isinstance(t, TyRefine):
        return _wrap('{%s : %s | %s}' % (t.name, show_type(t.base), show(t.pred)), 12, need)
    if isinstance(t, TyVec):
        length = show(t.n, 12) if isinstance(t.n, (Var, IntLit)) else '(' + show(t.n) + ')'
        return _wrap('Vec %s %s' % (length, show_type(t.elem, 12)), 11, need)
    if isinstance(t, TyFun):
        if t.param is None or t.param not in type_vars(t.rtype):
            left = show_type(t.ptype, 1)
        elif isinstance(t.ptype, TyRefine) and t.ptype.name == t.param:
            left = '(%s : %s | %s)' % (t.param, show_type(t.ptype.base), show(t.ptype.pred))
        else:
            left = '(%s : %s)' % (t.param, show_type(t.ptype, 1))
        return _wrap('%s → %s' % (left, show_type(t.rtype)), 0, need)
    raise TypeError('unknown type %r' % (t,))


def show_decl(d: Decl) -> str:
    if isinstance(d, (Sig, Prim)):
        return '%s%s : %s' % ('prim ' if isinstance(d, Prim) else '', d.name, show_type(d.type))
    if isinstance(d, Clause):
        parts = [d.name] + list(d.params)
        if d.guard is not None:
            parts += ['|', show(d.guard)]
        parts += ['≔', show(d.body)]
        return ' '.join(parts)
    return '  decreasing ' + ', '.join(d.names)


def show_program(decls: List[Decl]) -> str:
    """Canonical spelling of a parsed program (used for printing; `canonicalize` is what `aleth fmt` applies)."""
    return '\n'.join(show_decl(d) for d in decls) + '\n'


def canonicalize(src: str) -> str:
    """Rewrite operator aliases to their canonical symbols, in place.

    Comments, layout, names and literals are left exactly as written, so nothing a
    person or an agent wrote is lost.  Only spellings such as `->`, `<=`, `and` or
    `:=` change, and the result parses to the same program.
    """
    out: List[str] = []
    pos = 0
    for tok in tokenize(src):
        if tok.kind == 'op' and src[tok.start:tok.end] != tok.text:
            out.append(src[pos:tok.start])
            out.append(tok.text)
            pos = tok.end
    out.append(src[pos:])
    return ''.join(out)


# ------------------------------------------------------------------- utilities


def walk(e: Expr) -> Iterator[Expr]:
    """The expression and every sub-expression, including predicates inside annotations."""
    yield e
    if isinstance(e, Ann):
        yield from walk(e.expr)
        if isinstance(e.type, TyRefine):
            yield from walk(e.type.pred)
    elif isinstance(e, Un):
        yield from walk(e.expr)
    elif isinstance(e, Bin):
        yield from walk(e.left)
        yield from walk(e.right)
    elif isinstance(e, VecLit):
        for x in e.elems:
            yield from walk(x)
    elif isinstance(e, Index):
        yield from walk(e.vec)
        yield from walk(e.idx)
    elif isinstance(e, If):
        for cond, body in e.branches:
            yield from walk(cond)
            yield from walk(body)
        yield from walk(e.else_body)
    elif isinstance(e, Let):
        yield from walk(e.value)
        yield from walk(e.body)
    elif isinstance(e, App):
        yield from walk(e.head)
        for a in e.args:
            yield from walk(a)


def free_vars(e: Expr) -> Set[str]:
    if isinstance(e, Var):
        return {e.name}
    if isinstance(e, Ann):
        return free_vars(e.expr) | set(type_vars(e.type))
    if isinstance(e, Let):
        return free_vars(e.value) | (free_vars(e.body) - {e.name})
    if isinstance(e, (IntLit, RealLit, BoolLit, StrLit, Hole)):
        return set()
    out: Set[str] = set()
    for part in _children(e):
        out |= free_vars(part)
    return out


def _children(e: Expr) -> List[Expr]:
    if isinstance(e, Un):
        return [e.expr]
    if isinstance(e, Bin):
        return [e.left, e.right]
    if isinstance(e, VecLit):
        return list(e.elems)
    if isinstance(e, Index):
        return [e.vec, e.idx]
    if isinstance(e, If):
        return [x for pair in e.branches for x in pair] + [e.else_body]
    if isinstance(e, App):
        return [e.head] + list(e.args)
    return []


def type_vars(t: Type) -> Set[str]:
    if isinstance(t, TyBase):
        return set()
    if isinstance(t, TyRefine):
        return set(type_vars(t.base)) | (free_vars(t.pred) - {t.name})
    if isinstance(t, TyVec):
        return set(free_vars(t.n)) | set(type_vars(t.elem))
    if isinstance(t, TyFun):
        out = set(type_vars(t.ptype)) | set(type_vars(t.rtype))
        if t.param is not None:
            out.discard(t.param)
        return out
    return set()


def fresh(base: str, avoid: Set[str]) -> str:
    """A name based on `base` that is not in `avoid`."""
    name = base
    while name in avoid:
        name += '′'
    return name


def subst(e: Expr, x: str, rep: Expr, avoid: Set[str]) -> Expr:
    """Capture-avoiding substitution of `rep` for the free variable `x`."""
    if isinstance(e, Var):
        return rep if e.name == x else e
    if isinstance(e, Ann):
        return Ann(subst(e.expr, x, rep, avoid), subst_type(e.type, x, rep, avoid), e.span)
    if isinstance(e, Un):
        return Un(e.op, subst(e.expr, x, rep, avoid), e.span)
    if isinstance(e, Bin):
        return Bin(e.op, subst(e.left, x, rep, avoid), subst(e.right, x, rep, avoid), e.span)
    if isinstance(e, VecLit):
        return VecLit([subst(a, x, rep, avoid) for a in e.elems], e.span)
    if isinstance(e, Index):
        return Index(subst(e.vec, x, rep, avoid), subst(e.idx, x, rep, avoid), e.span)
    if isinstance(e, If):
        return If([(subst(c, x, rep, avoid), subst(b, x, rep, avoid)) for c, b in e.branches],
                  subst(e.else_body, x, rep, avoid), e.span)
    if isinstance(e, App):
        return App(subst(e.head, x, rep, avoid), [subst(a, x, rep, avoid) for a in e.args], e.span)
    if isinstance(e, Let):
        value = subst(e.value, x, rep, avoid)
        if e.name == x:
            return Let(e.name, value, e.body, e.span)
        body = e.body
        if e.name in free_vars(rep) and x in free_vars(body):
            y = fresh(e.name, avoid | free_vars(rep) | free_vars(body))
            body = subst(body, e.name, Var(y, e.span), avoid)
            return Let(y, value, subst(body, x, rep, avoid), e.span)
        return Let(e.name, value, subst(body, x, rep, avoid), e.span)
    return e


def subst_type(t: Type, x: str, rep: Expr, avoid: Set[str]) -> Type:
    if isinstance(t, TyBase):
        return t
    if isinstance(t, TyVec):
        return TyVec(subst(t.n, x, rep, avoid), subst_type(t.elem, x, rep, avoid))
    if isinstance(t, TyRefine):
        base = subst_type(t.base, x, rep, avoid)
        if t.name == x:
            return TyRefine(t.name, base, t.pred)
        name, pred = t.name, t.pred
        if name in free_vars(rep) and x in free_vars(pred):
            name = fresh(name, avoid | free_vars(rep) | free_vars(pred))
            pred = subst(pred, t.name, Var(name, pred.span), avoid)
        return TyRefine(name, base, subst(pred, x, rep, avoid))
    if isinstance(t, TyFun):
        ptype = subst_type(t.ptype, x, rep, avoid)
        if t.param == x:
            return TyFun(t.param, ptype, t.rtype)
        param, rtype = t.param, t.rtype
        if param is not None and param in free_vars(rep) and x in type_vars(rtype):
            param = fresh(param, avoid | free_vars(rep) | type_vars(rtype))
            rtype = subst_type(rtype, t.param, Var(param, ZERO_SPAN), avoid)
        return TyFun(param, ptype, subst_type(rtype, x, rep, avoid))
    return t


ZERO_SPAN = Span(0, 0, 0, 0, 0, 0)


def program_names(decls: List[Decl]) -> Set[str]:
    """Every identifier that occurs anywhere in a program (used to invent fresh names)."""
    names: Set[str] = set()

    def scan(e: Expr) -> None:
        for part in walk(e):
            if isinstance(part, Var):
                names.add(part.name)
            elif isinstance(part, Hole):
                names.add(part.name)
            elif isinstance(part, Ann):
                names.update(_type_names(part.type))

    for d in decls:
        if isinstance(d, (Sig, Prim)):
            names.add(d.name)
            names |= _type_names(d.type)
        elif isinstance(d, Clause):
            names.add(d.name)
            names |= set(d.params)
            scan(d.body)
            if d.guard is not None:
                scan(d.guard)
        else:
            names |= set(d.names)
    return names


def _type_names(t: Type) -> Set[str]:
    if isinstance(t, TyBase):
        return set()
    if isinstance(t, TyRefine):
        return {t.name} | _type_names(t.base) | free_vars(t.pred)
    if isinstance(t, TyVec):
        return free_vars(t.n) | _type_names(t.elem)
    if isinstance(t, TyFun):
        out = _type_names(t.ptype) | _type_names(t.rtype)
        if t.param is not None:
            out.add(t.param)
        return out
    return set()
