"""Tests for the decision procedure.

The integer elimination is cross-validated against brute force on thousands of
random formulas: whenever brute force finds a solution inside a small box, the
procedure must answer "satisfiable", and whenever it answers "satisfiable" the
model it returns must satisfy the formula.
"""
import itertools
import random
import unittest

from aleth import solve as S


def v(name):
    return S.P(0, {name: 1})


ONE = S.P(1)
TWO = S.P(2)


def models_ok(formula, status, model):
    if status == 'sat':
        assert S.holds(formula, model), (formula, model)


class Basics(unittest.TestCase):
    def test_valid_implication(self):
        self.assertEqual(S.valid([S.le(v('a'), v('b'))], S.le(v('a'), S.p_add(v('b'), ONE))), ('valid', None))

    def test_a_tightened_goal_is_not_valid(self):
        # a ≤ b does not give a + 1 ≤ b: equality of a and b is a counterexample
        status, model = S.valid([S.le(v('a'), v('b'))], S.le(S.p_add(v('a'), ONE), v('b')))
        self.assertEqual(status, 'invalid')
        self.assertEqual(model['a'], model['b'])

    def test_invalid_gives_real_counterexample(self):
        hyps = [S.le(v('a'), v('b'))]
        goal = S.le(S.p_add(v('a'), TWO), v('b'))
        status, model = S.valid(hyps, goal)
        self.assertEqual(status, 'invalid')
        self.assertTrue(all(S.holds(h, model) for h in hyps))
        self.assertFalse(S.holds(goal, model))

    def test_integers_are_not_rationals(self):
        def lhs(**coefs):
            return S.P(0, coefs)
        self.assertEqual(S.satisfiable(S.eq(S.p_scale(v('x'), 2), ONE))[0], 'unsat')
        self.assertEqual(S.satisfiable(S.eq(lhs(x=4, y=2), ONE))[0], 'unsat')
        # 12x + 8y + 20z is always a multiple of 4, so it never equals 9
        self.assertEqual(S.satisfiable(S.eq(lhs(x=12, y=8, z=20), S.P(9)))[0], 'unsat')
        # equalities without any unit coefficient still have solutions
        for poly, k in ((lhs(x=2, y=3), 7), (lhs(x=6, y=10, z=15), 1), (lhs(x=12, y=8, z=21), 9)):
            formula = S.eq(poly, S.P(k))
            res = S.satisfiable(formula)
            self.assertEqual(res[0], 'sat', formula)
            models_ok(formula, res[0], res[1])

    def test_multiples_only_at_multiples(self):
        lower, upper = S.le(ONE, S.p_scale(v('x'), 5)), S.le(S.p_scale(v('x'), 5), S.P(4))
        self.assertEqual(S.satisfiable(S.and_all([lower, upper]))[0], 'unsat')
        upper = S.le(S.p_scale(v('x'), 5), S.P(6))
        status, model = S.satisfiable(S.and_all([S.le(TWO, S.p_scale(v('x'), 5)), upper]))
        self.assertEqual(status, 'sat')
        self.assertEqual(model['x'] % 5, 1)      # 5·x is a multiple of 5 in [2, 6]: only 5

    def test_unequality_splits(self):
        self.assertEqual(S.satisfiable(S.NOT(S.eq(v('x'), v('x'))))[0], 'unsat')
        status, model = S.satisfiable(S.and_all([S.NOT(S.eq(v('x'), v('y'))), S.le(v('x'), v('y'))]))
        self.assertEqual(status, 'sat')
        self.assertLess(model['x'], model['y'])

    def test_booleans(self):
        p, q = S.bv('p'), S.bv('q')
        self.assertEqual(S.satisfiable(S.and_all([p, S.NOT(p)]))[0], 'unsat')
        self.assertEqual(S.satisfiable(S.and_all([S.IMPLIES(p, q), p, S.NOT(q)]))[0], 'unsat')
        self.assertEqual(S.satisfiable(S.and_all([S.IFF(p, q), S.NOT(p), q]))[0], 'unsat')
        status, model = S.satisfiable(S.and_all([S.IMPLIES(p, q), S.NOT(S.IFF(p, q))]))
        self.assertEqual(status, 'sat')
        self.assertNotEqual(model['p'], model['q'])

    def test_negation_normalisation(self):
        # ¬(a < b ∧ b < c) with integers is b ≥ a ∨ c ≥ b
        a, b = v('a'), v('b')
        # ¬(a ≤ b) is b + 1 ≤ a over the integers, so it contradicts a ≤ b …
        self.assertEqual(S.satisfiable(S.and_all([S.NOT(S.le(a, b)), S.le(a, b)]))[0], 'unsat')
        # … but sits exactly one step above it
        status, model = S.satisfiable(S.and_all([S.NOT(S.le(a, b)), S.le(a, S.p_add(b, ONE))]))
        self.assertEqual((status, model['a'] - model['b']), ('sat', 1))
        # strict bounds negate cleanly too
        self.assertEqual(S.satisfiable(S.and_all([S.NOT(S.le(S.p_add(a, ONE), b)), S.le(S.p_add(a, ONE), b)]))[0], 'unsat')

    def test_budget_is_reported_not_guessed(self):
        # 25 paired disjunctions have 2^25 conjunctions, past the expansion budget
        formula = S.and_all([S.or_all([S.bv('a%d' % i), S.bv('b%d' % i)]) for i in range(25)])
        with self.assertRaises(S.Unknown):
            S.satisfiable(formula)

    def test_unbounded_is_fine(self):
        formula = S.le(S.p_scale(v('x'), 3), S.p_scale(v('y'), -7))
        status, model = S.satisfiable(formula)
        self.assertEqual(status, 'sat')
        models_ok(formula, status, model)

    def test_polynomial_show(self):
        self.assertEqual(S.p_show(S.P(-1, {'x': 2, 'y': -1})), '2·x − y − 1')
        self.assertEqual(S.p_show(S.P(0)), '0')


INTS = ['x', 'y']
BOOLS = ['p', 'q']
BOX = list(range(-5, 6))


def rnd_poly(r):
    return S.P(r.randint(-6, 6), {name: r.randint(-4, 4) for name in INTS if r.random() < 0.55})


def rnd_atom(r):
    if r.random() < 0.12:
        return S.bv(r.choice(BOOLS))
    a, b = rnd_poly(r), rnd_poly(r)
    return S.le(a, b) if r.random() < 0.6 else S.eq(a, b)


def rnd_formula(r, depth=3):
    if depth == 0 or r.random() < 0.3:
        return rnd_atom(r)
    kind = r.choice(['and', 'or', 'not', 'implies', 'iff'])
    if kind == 'not':
        return S.NOT(rnd_formula(r, depth - 1))
    if kind == 'and':
        return S.and_all([rnd_formula(r, depth - 1) for _ in range(r.randint(1, 3))])
    if kind == 'or':
        return S.or_all([rnd_formula(r, depth - 1) for _ in range(r.randint(1, 3))])
    if kind == 'implies':
        return S.IMPLIES(rnd_formula(r, depth - 1), rnd_formula(r, depth - 1))
    return S.IFF(rnd_formula(r, depth - 1), rnd_formula(r, depth - 1))


class AgainstBruteForce(unittest.TestCase):
    def test_random_formulas(self):
        r = random.Random(20261225)
        unknown = 0
        found_in_box = 0
        for _ in range(800):
            formula = rnd_formula(r)
            try:
                status, model = S.satisfiable(formula)
            except S.Unknown:
                unknown += 1
                continue
            brute = any(S.holds(formula, dict(zip(INTS, ints), **dict(zip(BOOLS, bools))))
                        for ints in itertools.product(BOX, BOX) for bools in itertools.product([False, True], repeat=2))
            found_in_box += brute
            if status == 'sat':
                self.assertTrue(S.holds(formula, model), formula)
            else:
                self.assertFalse(brute, ('solver said unsat, brute force found a solution', formula))
        self.assertLess(unknown, 8)
        self.assertGreater(found_in_box, 100)       # the sample actually exercises the satisfiable side


if __name__ == '__main__':
    unittest.main()
