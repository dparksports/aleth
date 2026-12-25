"""Tests for the math notation: lexing, parsing, and the canonical printer."""
import unittest

from aleth import syntax as S


def canon(source: str) -> str:
    """Parse an expression and print it in canonical form."""
    return S.show(S.parse_expr(source))


def canon_type(source: str) -> str:
    p = S.Parser(S.tokenize(source))
    return S.show_type(p.parse_type())


def canon_program(source: str) -> str:
    return S.show_program(S.parse_program(source))


class Expressions(unittest.TestCase):
    def test_ascii_spellings_become_symbols(self):
        self.assertEqual(canon('not a and b or c -> d <=> e'), '¬a ∧ b ∨ c → d ↔ e')
        self.assertEqual(canon('a != b and x <= 3 or y >= 4 * x + 1 / 2 mod 3'), 'a ≠ b ∧ x ≤ 3 ∨ y ≥ 4·x + 1 / 2 mod 3')
        self.assertEqual(canon('a == b or ~ true and false'), 'a = b ∨ ¬⊤ ∧ ⊥')

    def test_precedence_and_associativity(self):
        self.assertEqual(canon('a + b * c'), 'a + b·c')
        self.assertEqual(canon('(a + b) * c'), '(a + b)·c')
        self.assertEqual(canon('a - (b - c)'), 'a − (b − c)')
        self.assertEqual(canon('a - b - c'), 'a − b − c')
        self.assertEqual(canon('a -> b -> c'), 'a → b → c')
        self.assertEqual(canon('(a -> b) -> c'), '(a → b) → c')
        self.assertEqual(canon('not a = b'), '¬(a = b)')               # read as ¬(a = b)
        self.assertEqual(canon('not (a and b)'), '¬(a ∧ b)')
        self.assertEqual(canon('a + 1 < b + 2'), 'a + 1 < b + 2')

    def test_negation_reaches_comparisons(self):
        e = S.parse_expr('¬ a = b')
        self.assertEqual((e.op, e.expr.op), ('¬', '='))

    def test_chained_comparisons(self):
        e = S.parse_expr('0 < n < 10')
        self.assertEqual(S.show(e), '0 < n ∧ n < 10')

    def test_application(self):
        self.assertEqual(canon('f a (b + c) ?h 3'), 'f a (b + c) ?h 3')
        self.assertEqual(canon('f g x'), 'f g x')
        self.assertEqual(canon('f - 3'), 'f − 3')                     # binary minus, not a negative argument
        self.assertEqual(canon('f (-3)'), 'f (−3)')

    def test_conditionals_and_bindings(self):
        self.assertEqual(canon('if a then 1 else 2'), 'if a then 1 else 2')
        self.assertEqual(canon('if a then 1 elif b then 2 else 3'), 'if a then 1 elif b then 2 else 3')
        self.assertEqual(canon('1 + (if a then 1 else 2)'), '1 + (if a then 1 else 2)')
        self.assertEqual(canon('let x = a + 1 in x * 2'), 'let x ≔ a + 1 in x·2')
        self.assertEqual(canon('let x := 1 in let y := x in y'), 'let x ≔ 1 in let y ≔ x in y')

    def test_annotations_and_holes(self):
        self.assertEqual(canon('(a + 1 : {z : ℤ | z > 0})'), '(a + 1 : {z : ℤ | z > 0})')
        e = S.parse_expr('f ?hole')
        self.assertEqual(e.args[0].name, 'hole')
        e = S.parse_expr('?')
        self.assertEqual(e.name, '_1')                            # anonymous holes get generated names

    def test_text(self):
        self.assertEqual(canon('"say \\"hi\\""'), '"say \\"hi\\""')

    def test_printing_reparses_to_the_same_tree(self):
        sources = [
            'a + b·c − (d mod 3)', 'x ∧ (y ∨ ¬z) → x ↔ z', 'if a < b then a else b + 1',
            'let x ≔ f (a + 1) in g x ?h', '(a + 1 : {z : ℤ | z > 0}) + 2', 'f (−3) (−x) 7',
            '0 < n < 10 ∧ n ≠ 5', 'a → b → c ∧ d ∨ e',
        ]
        for src in sources:
            once = canon(src)
            self.assertEqual(canon(once), once, src)


class Types(unittest.TestCase):
    def test_canonical_forms(self):
        self.assertEqual(canon_type('int -> int'), 'ℤ → ℤ')
        self.assertEqual(canon_type('(n : int | n >= 0) -> {z : int | z >= n}'), '(n : ℤ | n ≥ 0) → {z : ℤ | z ≥ n}')
        self.assertEqual(canon_type('(x : {x : ℤ | x ≠ 0}) → ℤ'), '{x : ℤ | x ≠ 0} → ℤ')   # unused binder names are dropped
        self.assertEqual(canon_type('(f : (ℤ → ℤ)) → ℤ'), '(ℤ → ℤ) → ℤ')           # unused binder names are dropped
        self.assertEqual(canon_type('ℤ → ℤ → {b : bool | b}'), 'ℤ → ℤ → {b : 𝔹 | b}')
        self.assertEqual(canon_type('bool -> text'), '𝔹 → 𝕊')

    def test_dependent_arrow_binds_its_name(self):
        t = S.Parser(S.tokenize('(n : ℤ | n ≥ 0) → {z : ℤ | z ≥ n}')).parse_type()
        self.assertEqual(type(t).__name__, 'TyFun')
        self.assertEqual(t.param, 'n')
        self.assertEqual(set(S.type_vars(t.rtype)), {'n'})
        self.assertEqual(S.type_vars(t), set())


class Programs(unittest.TestCase):
    PROGRAM = (
        '-- sign, by guarded clauses\n'
        'sign : int -> int\n'
        'sign n | n < 0 := -1\n'
        'sign n | n == 0 := 0\n'
        'sign n | n > 0 := 1\n'
        '\n'
        'fact : (n : int | n >= 0) -> int\n'
        'fact n | n == 0 := 1\n'
        'fact n | n > 0 := n * fact (n - 1)\n'
        '  decreasing n\n'
        'c : int\n'
        'c := 4; d : int\n'
        'd := (c +\n'
        '     1)\n'
    )
    CANONICAL = (
        'sign : ℤ → ℤ\n'
        'sign n | n < 0 ≔ −1\n'
        'sign n | n = 0 ≔ 0\n'
        'sign n | n > 0 ≔ 1\n'
        'fact : {n : ℤ | n ≥ 0} → ℤ\n'
        'fact n | n = 0 ≔ 1\n'
        'fact n | n > 0 ≔ n·fact (n − 1)\n'
        '  decreasing n\n'
        'c : ℤ\n'
        'c ≔ 4\n'
        'd : ℤ\n'
        'd ≔ c + 1\n'
    )

    def test_canonical_program(self):
        decls = S.parse_program(self.PROGRAM)
        self.assertEqual([type(d).__name__ for d in decls],
                         ['Sig', 'Clause', 'Clause', 'Clause', 'Sig', 'Clause', 'Clause', 'Measure', 'Sig', 'Clause', 'Sig', 'Clause'])
        self.assertEqual(canon_program(self.PROGRAM), self.CANONICAL)
        self.assertEqual(canon_program(self.CANONICAL), self.CANONICAL)      # canonical form is a fixed point

    def test_positions_are_reported(self):
        decls = S.parse_program(self.PROGRAM)
        self.assertEqual((decls[1].span.line, decls[1].span.col), (3, 1))
        text = 'c +\n     1'
        self.assertEqual((decls[11].body.span.start, decls[11].body.span.end),
                         (self.PROGRAM.index(text), self.PROGRAM.index(text) + len(text)))

    def test_program_names(self):
        names = S.program_names(S.parse_program(self.PROGRAM + 'holey x ≔ ?later\n'))
        self.assertTrue({'sign', 'n', 'fact', 'c', 'd', 'later', 'holey', 'x'} <= names)


class Errors(unittest.TestCase):
    def test_parse_error_names_the_place(self):
        with self.assertRaises(S.ParseError) as ctx:
            S.parse_program('f : ℤ\nf ≔ 1 +\n')
        self.assertIn('line 2', str(ctx.exception))

    def test_unexpected_character(self):
        with self.assertRaises(S.LexError):
            S.parse_program('f ≔ 1 # 2\n')

    def test_unterminated_text(self):
        with self.assertRaises(S.LexError):
            S.parse_program('f ≔ "abc\n')


class Utilities(unittest.TestCase):
    def test_substitution_avoids_capture(self):
        e = S.parse_expr('let y ≔ x in y + x')
        names = {'x', 'y', 'z'}
        r = S.subst(e, 'x', S.parse_expr('y + 1'), names)
        self.assertEqual(S.show(r), 'let y′ ≔ y + 1 in y′ + (y + 1)')

    def test_free_variables(self):
        self.assertEqual(S.free_vars(S.parse_expr('let x ≔ a in x + b')), {'a', 'b'})
        self.assertEqual(S.free_vars(S.parse_expr('(a : {z : ℤ | z > c}) + d')), {'a', 'c', 'd'})


if __name__ == '__main__':
    unittest.main()
