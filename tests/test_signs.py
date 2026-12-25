"""The sign layer, checked against exact evaluation on random programs.

For each random program the kernel says `done`, no input may violate the result condition: that is
sampled (small values, exact rationals, every combination) to catch a wrong rule.  Whenever the
kernel reports a counterexample, that input must really satisfy the hypotheses and fail the goal.
"""
import itertools
import random
import unittest
from fractions import Fraction

from aleth import kernel as K
from aleth import syntax as Sx


def real_term(rng, depth, names):
    if depth == 0 or rng.random() < 0.25:
        if names and rng.random() < 0.6:
            return rng.choice(names)
        return rng.choice(['0.0', '0.5', '1.0', '2.0', '3.0', '1.5'])
    if rng.random() < 0.15:
        return '(−%s)' % real_term(rng, depth - 1, names)
    a, b = real_term(rng, depth - 1, names), real_term(rng, depth - 1, names)
    op = rng.choice(['+', '−', '·', '/'])
    if op == '/':
        b = rng.choice(['2.0', '0.5', '4.0', '1.5'])          # a constant divisor, so the term is total
    return '(%s %s %s)' % (a, op, b)


def int_term(rng, depth, names):
    if depth == 0 or rng.random() < 0.3:
        if names and rng.random() < 0.6:
            return rng.choice(names)
        return str(rng.choice([0, 1, 2, 3]))
    a, b = int_term(rng, depth - 1, names), int_term(rng, depth - 1, names)
    op = rng.choice(['+', '−', '·', 'mod'])
    if op == 'mod':
        b = str(rng.choice([2, 3, 5]))
    return '(%s %s %s)' % (a, op, b)


REAL_HYPOTHESES = ['%s > 0', '%s < 0', '%s ≥ 0', '%s ≤ 0', '%s ≠ 0', None, None]
INT_HYPOTHESES = ['%s > 0', '%s < 0', '%s ≥ 0', '%s ≤ 0', '%s ≥ 1', '%s ≠ 0', None, None]
REAL_VALUES = [Fraction(-2), Fraction(-1), Fraction(-1, 2), Fraction(-1, 4), Fraction(0),
               Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2)]
INT_VALUES = [-2, -1, 0, 1, 2, 3]


def result_pred(src):
    """The result condition of a program's signature, with its binder renamed `w`."""
    t = Sx.parse_program(src)[0].type
    while isinstance(t, Sx.TyFun):
        t = t.rtype
    return Sx.subst(t.pred, t.name, Sx.Var('w', Sx.ZERO_SPAN), set())


class SignsAreSound(unittest.TestCase):
    def run_kind(self, seed, count, kind):
        rng = random.Random(seed)
        real = kind == 'real'
        names = (['x', 'y', 'z'] if real else ['n', 'm'])[:rng.randint(1, 3 if real else 2)]
        term = real_term if real else int_term
        hypotheses = REAL_HYPOTHESES if real else INT_HYPOTHESES
        values = REAL_VALUES if real else INT_VALUES
        base = Sx.REAL if real else Sx.INT
        outcomes = {'done': 0, 'refuted': 0, 'unknown': 0}
        for _ in range(count):
            stated = [rng.choice(hypotheses) for _ in names]
            stated = [h % n if h else None for h, n in zip(stated, names)]
            params = ['(' + n + (' : ℝ | ' + h + ')' if h else ' : ℝ)') if real else '(' + n + (' : ℤ | ' + h + ')' if h else ' : ℤ)')
                      for n, h in zip(names, stated)]
            result = rng.choice(['{w : ℝ | w > 0}', '{w : ℝ | w ≥ 0}'] if real else ['{w : ℤ | w > 0}', '{w : ℤ | w ≥ 0}'])
            body = term(rng, rng.randint(1, 3), names)
            src = 'f : %s → %s\nf %s ≔ %s\n' % (' → '.join(params), result, ' '.join(names), body)
            report = K.check_source(src)
            codes = [d.code for d in report.diags]
            self.assertNotIn('E-TYPE', codes, (src, [d.message for d in report.diags]))
            self.assertNotIn('E-COND', codes, (src, [d.message for d in report.diags]))
            logic = K.Logic({}, set(), set(names), {n: base for n in names}, {})
            hyps = [Sx.parse_expr(h) for h in stated if h]
            pred = result_pred(src)
            if 'E-FRAGMENT' in codes:
                outcomes['unknown'] += 1
            elif 'E-RESULT' in codes:
                outcomes['refuted'] += 1
                d = next(d for d in report.diags if d.code == 'E-RESULT')
                env = {n: d.fields['counterexample'][n] for n in names}
                # the reported input satisfies every hypothesis and fails the result condition
                self.assertTrue(all(logic.value(h, env) for h in hyps), (src, env))
                try:
                    fails = logic.value(pred, dict(env, w=logic.value(Sx.parse_expr(body), env)))
                except K.NotGround:
                    self.fail((src, env, d.fields['counterexample']))
                self.assertFalse(fails, (src, env))
            else:
                self.assertEqual(codes, [], (src, [d.message for d in report.diags]))
                outcomes['done'] += 1
                # nothing the kernel has accepted may fail on any input
                for combo in itertools.product(values, repeat=len(names)):
                    env = dict(zip(names, combo))
                    if all(logic.value(h, env) for h in hyps):
                        w = logic.value(Sx.parse_expr(body), env)
                        self.assertTrue(logic.value(pred, dict(env, w=w)), (src, env, 'the result is', w))
        return outcomes

    def test_real_terms(self):
        outcomes = self.run_kind(20261225, 400, 'real')
        self.assertGreater(outcomes['done'], 100)
        self.assertGreater(outcomes['refuted'], 20)

    def test_integer_terms(self):
        outcomes = self.run_kind(1225, 400, 'int')
        self.assertGreater(outcomes['done'], 100)
        self.assertGreater(outcomes['refuted'], 20)


if __name__ == '__main__':
    unittest.main()
