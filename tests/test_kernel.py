"""Tests for the kernel: which conditions it proves, which it reports, and what it says about them."""
import os
import unittest

from aleth import kernel as K

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples')


def check(src: str) -> K.Report:
    return K.check_source(src)


def codes(src: str):
    return [d.code for d in check(src).diags]


def only(src: str, code: str):
    """The single diagnostic with the given code."""
    found = [d for d in check(src).diags if d.code == code]
    assert len(found) == 1, (code, [d.code for d in check(src).diags])
    return found[0]


SIGN = '''
sign : ℤ → ℤ
sign n | n < 0 ≔ −1
sign n | n = 0 ≔ 0
sign n | n > 0 ≔ 1
'''


class BranchConditions(unittest.TestCase):
    def test_guarded_clauses_that_cover_everything_pass(self):
        report = check(SIGN)
        self.assertEqual((report.state, report.diags), ('done', []))

    def test_uncovered_inputs_are_named(self):
        src = '''
bucket : ℤ → 𝕊
bucket n | n < 0 ≔ "low"
bucket n | n > 100 ≔ "high"
'''
        d = only(src, 'E-COVER')
        n = d.fields['counterexample']['n']
        self.assertTrue(0 <= n <= 100, d.fields)                   # a concrete input that no clause takes
        self.assertEqual(d.fields['repairs'][0]['kind'], 'catch_all')
        self.assertIn('bucket n | ¬(n < 0) ∧ ¬(n > 100) ≔ ?h_1', d.fields['repairs'][0]['description'])

    def test_parameter_refinements_count_towards_coverage(self):
        src = '''
half : (n : ℤ | n ≥ 0) → ℤ
half n | n ≥ 1 ≔ n − 1
half n | n = 0 ≔ 0
'''
        self.assertEqual(check(src).state, 'done')
        src = '''
half : (n : ℤ | n ≥ 2) → ℤ
half n | n ≥ 3 ≔ n − 1
'''
        self.assertEqual(codes(src), ['E-COVER'])

    def test_unreachable_and_overlapping_clauses_are_warnings(self):
        src = '''
f : ℤ → ℤ
f n | n mod 2 = 0 ≔ 1                            -- evens
f n | n > 10 ≔ 2                                  -- partly shadowed: even inputs above 10 took the clause above
f n | n > 0 ∧ n ≤ 0 ≔ 3                           -- impossible
f n ≔ 0                                           -- never reached: the catch-all below comes first? no, this is last
'''
        self.assertEqual(codes(src), ['W-OVERLAP', 'W-UNREACH'])
        self.assertEqual(check(src).state, 'done')                # warnings do not block

    def test_clause_after_an_unguarded_one_is_unreachable(self):
        src = 'f : ℤ → ℤ\nf n ≔ 0\nf n | n > 0 ≔ 1\n'
        self.assertEqual(codes(src), ['W-UNREACH'])

    def test_redundant_guard_conjuncts_are_pointed_out(self):
        src = '''
f : (n : ℤ | n ≥ 0) → ℤ
f n | n ≥ 0 ∧ n > 3 ≔ 1
f n ≔ 0
'''
        self.assertEqual(codes(src), ['W-REDUNDANT'])
        self.assertEqual(only(src, 'W-REDUNDANT').fields['conjunct'], 'n ≥ 0')

    def test_path_conditions_hold_inside_branches(self):
        src = '''
clamp : (x : ℤ) → (hi : ℤ) → (lo : ℤ | lo ≤ hi) → {z : ℤ | lo ≤ z ∧ z ≤ hi}
clamp x hi lo ≔ if x < lo then lo else if x > hi then hi else x

max : (a : ℤ) → (b : ℤ) → {z : ℤ | z = a ∨ z = b}
max a b ≔ if a ≥ b then a else b

abs : ℤ → {z : ℤ | z ≥ 0}
abs n ≔ if n < 0 then 0 − n else n
'''
        report = check(src)
        self.assertEqual((report.state, [d.code for d in report.diags]), ('done', []))

    def test_a_wrong_branch_result_is_reported_with_a_counterexample(self):
        src = 'abs : ℤ → {z : ℤ | z ≥ 0}\nabs n ≔ if n < 0 then 0 − n else n − 1\n'
        d = only(src, 'E-RESULT')
        self.assertGreaterEqual(d.fields['counterexample']['n'], 0)   # a concrete input from the other branch
        self.assertEqual(d.fields['needed'], 'n − 1 ≥ 0')
        self.assertEqual(d.fields['known'], ['¬(n < 0)'])             # the branch condition is known inside the branch
        self.assertEqual([r['kind'] for r in d.fields['repairs']], ['split', 'guard'])

    def test_bare_result_refinement(self):
        self.assertEqual(codes('abs : ℤ → {z : ℤ | z ≥ 0}\nabs n ≔ n\n'), ['E-RESULT'])
        self.assertEqual(check('succ : (n : ℤ) → {z : ℤ | z = n + 1}\nsucc n ≔ n + 1\n').state, 'done')
        self.assertEqual(codes('succ : (n : ℤ) → {z : ℤ | z = n + 1}\nsucc n ≔ n + 2\n'), ['E-RESULT'])


class Preconditions(unittest.TestCase):
    DIV = '''
div : (x : ℤ) → (y : ℤ | y ≠ 0) → ℤ
div x y ≔ x / y
'''

    def test_a_missing_precondition_is_calculated(self):
        report = check(self.DIV + 'ratio : (a : ℤ) → (b : ℤ) → ℤ\nratio a b ≔ div a b\n')
        d = only_report(report, 'E-COND')
        self.assertEqual(d.fields['needed'], 'b ≠ 0')
        self.assertEqual(d.fields['counterexample'], {'a': 0, 'b': 0})
        self.assertEqual(report.state, 'errors')

    def test_the_condition_follows_from_a_guard_or_a_refinement(self):
        ok = self.DIV + '''
safe : (a : ℤ) → (b : ℤ) → ℤ
safe a b | b ≠ 0 ≔ div a b
safe a b | b = 0 ≔ 0

half : ℤ → ℤ
half n ≔ div n 2
'''
        self.assertEqual(check(ok).diags, [])

    def test_division_by_a_variable_needs_a_condition(self):
        d = only('inv : ℤ → ℤ\ninv n ≔ 1 / n\n', 'E-COND')
        self.assertEqual(d.fields['needed'], 'n ≠ 0')
        self.assertEqual(codes('bad : ℤ → ℤ\nbad x ≔ x / 0\n'), ['E-COND'])
        self.assertEqual(codes('ok : ℤ → ℤ\nok x ≔ x mod 4\n'), [])

    def test_arithmetic_inside_conditions(self):
        src = '''
shift : (n : ℤ | n ≥ 1) → (k : ℤ | k ≥ 0) → {z : ℤ | z ≥ 1}
shift n k ≔ n + k

bounds : (n : ℤ | n > 0) → (i : ℤ | 0 ≤ i ∧ i < n) → {z : ℤ | z ≤ n ∧ z ≥ 1}
bounds n i ≔ i + 1
'''
        self.assertEqual(check(src).diags, [])

    def test_the_order_of_dependent_parameters_matters(self):
        # the refinement of `hi` may mention `lo`, but not the other way round
        self.assertEqual(codes('f : (hi : ℤ | hi ≥ lo) → (lo : ℤ) → ℤ\nf hi lo ≔ hi\n'), ['E-TYPE'])

    def test_a_local_hides_a_constant_of_the_same_name(self):
        # `one` is a parameter here, so nothing may be assumed about its value
        src = 'one : ℤ\none ≔ 1\ng : (one : ℤ) → {z : ℤ | z = 1}\ng one ≔ one\n'
        d = only(src, 'E-RESULT')
        self.assertNotEqual(d.fields['counterexample']['one'], 1)

    def test_constants_are_inlined_into_conditions(self):
        src = 'limit : ℤ\nlimit ≔ 100\nf : (n : ℤ | n < limit) → {z : ℤ | z < 101}\nf n ≔ n\n'
        self.assertEqual(check(src).diags, [])
        src = 'limit : ℤ\nlimit ≔ 100\nf : (n : ℤ | n < limit) → {z : ℤ | z < 99}\nf n ≔ n\n'
        d = only(src, 'E-RESULT')
        self.assertEqual(d.fields['counterexample'], {'n': 99})


class DivisionAndRemainder(unittest.TestCase):
    def test_remainder_by_a_constant_stays_decidable(self):
        src = '''
halve : (n : ℤ | n mod 2 = 0) → {z : ℤ | 2·z = n}
halve n ≔ n / 2
'''
        self.assertEqual(check(src).diags, [])

    def test_a_type_whose_condition_can_fail_is_reported_on_the_type(self):
        # `n mod k` is not defined for k = 0, so the result type itself is not well formed
        src = 'f : (n : ℤ) → (k : ℤ) → {z : ℤ | z ≥ n mod k}\nf n k ≔ n\n'
        self.assertEqual(codes(src), ['E-TYPE', 'E-FRAGMENT'])

    def test_remainder_by_a_variable_does_not(self):
        # with the divisor's condition given, the claim about the remainder is still undecidable
        # (and in fact false for n < 0, which the checker does not find)
        src = 'f : (n : ℤ) → (k : ℤ | k ≠ 0) → {z : ℤ | z ≥ n mod k}\nf n k ≔ n\n'
        self.assertEqual(codes(src), ['E-FRAGMENT'])

    def test_the_sign_of_a_product_is_proved(self):
        # positive · positive, negative · negative, zero · anything: decided by splitting on the sign of n
        src = 'sq : ℤ → {z : ℤ | z ≥ 0}\nsq n ≔ n·n\n'
        self.assertEqual(check(src).diags, [])

    def test_a_product_with_unknown_signs_is_refuted_with_an_example(self):
        src = 'prod : ℤ → ℤ → {z : ℤ | z ≥ 0}\nprod a b ≔ a·b\n'
        d = only(src, 'E-RESULT')
        self.assertEqual(d.fields['counterexample'], {'a': 1, 'b': -1})
        self.assertEqual(d.fields['walkthrough'], [{'expr': 'a·b', 'value': -1}, {'expr': 'a·b ≥ 0', 'value': False}])

    def test_what_stays_outside_the_fragment(self):
        # the checker knows no algebra: it cannot see that a·b and b·a are the same term
        src = 'comm : (a : ℤ) → (b : ℤ) → {z : ℤ | z = a·b}\ncomm a b ≔ b·a\n'
        self.assertEqual(codes(src), ['E-FRAGMENT'])


class Termination(unittest.TestCase):
    def test_a_decreasing_parameter_proves_termination(self):
        src = '''
fact : (n : ℤ | n ≥ 0) → ℤ
fact n | n = 0 ≔ 1
fact n | n > 0 ≔ n·fact (n − 1)
  decreasing n
'''
        self.assertEqual(check(src).diags, [])

    def test_the_measure_is_found_automatically(self):
        src = 'down : ℤ → ℤ\ndown n | n ≤ 0 ≔ 0\ndown n | n > 0 ≔ down (n − 1)\n'
        self.assertEqual(check(src).diags, [])

    def test_a_call_that_does_not_shrink_anything_is_rejected(self):
        d = only('loop : ℤ → ℤ\nloop n ≔ loop n\n', 'E-TERM')
        self.assertEqual(d.fields['counterexample'], {'n': 0})
        self.assertEqual(codes('grow : ℤ → ℤ\ngrow n ≔ grow (n + 1)\n'), ['E-TERM'])
        self.assertEqual(codes('stuck : ℤ → ℤ\nstuck n | n > 0 ≔ stuck (n + 1)\nstuck n ≔ 0\n'), ['E-TERM'])

    def test_branch_conditions_help_the_measure(self):
        # n − 1 is smaller than n only when n ≥ 1, which the guard provides
        src = 'f : ℤ → ℤ\nf n | n ≥ 1 ≔ f (n − 1)\nf n ≔ 0\n'
        self.assertEqual(check(src).diags, [])
        src = 'f : ℤ → ℤ\nf n ≔ if n ≥ 1 then f (n − 1) else 0\n'
        self.assertEqual(check(src).diags, [])

    def test_lexicographic_measures(self):
        src = '''
ack : (m : ℤ | m ≥ 0) → (n : ℤ | n ≥ 0) → {z : ℤ | z ≥ 0}
ack m n | m = 0 ≔ n + 1
ack m n | m > 0 ∧ n = 0 ≔ ack (m − 1) 1
ack m n | m > 0 ∧ n > 0 ≔ ack (m − 1) (ack m (n − 1))
  decreasing m, n
'''
        self.assertEqual(check(src).diags, [])
        src = src.replace('decreasing m, n', 'decreasing n, m')
        self.assertIn('E-TERM', codes(src))

    def test_measure_names_must_be_parameters(self):
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ 0\n  decreasing q\n'), ['E-MEASURE'])


class Holes(unittest.TestCase):
    def test_a_hole_becomes_a_goal_with_its_context(self):
        src = '''
safe : (a : ℤ) → (b : ℤ) → ℤ
safe a b ≔ if b ≠ 0 then div a b else ?h1
'''
        report = check('div : (x : ℤ) → (y : ℤ | y ≠ 0) → ℤ\ndiv x y ≔ x / y\n' + src)
        self.assertEqual((report.state, report.errors), ('goals', []))
        g = report.goals[0]
        self.assertEqual(g.name, 'h1')
        self.assertEqual(g.to_dict()['type'], 'ℤ')
        self.assertEqual(g.to_dict()['hypotheses'], ['¬(b ≠ 0)'])
        self.assertEqual([l['name'] for l in g.to_dict()['locals']], ['a', 'b'])

    def test_an_annotated_hole_carries_a_refinement(self):
        src = 'f : (n : ℤ) → ℤ\nf n ≔ (?h : {z : ℤ | z > n})\n'
        report = check(src)
        self.assertEqual(report.goals[0].to_dict()['type'], '{z : ℤ | z > n}')

    def test_obligations_that_wait_on_a_hole_are_not_errors_yet(self):
        src = 'div : (x : ℤ) → (y : ℤ | y ≠ 0) → ℤ\ndiv x y ≔ x / y\nf : ℤ → ℤ\nf a ≔ div a ?d\n'
        report = check(src)
        self.assertEqual((report.state, report.errors), ('goals', []))
        self.assertEqual(report.goals[0].to_dict()['type'], '{y : ℤ | y ≠ 0}')

    def test_a_hole_in_a_guard(self):
        src = 'f : ℤ → ℤ\nf n | ?g ≔ 1\nf n ≔ 0\n'
        report = check(src)
        self.assertEqual((report.state, [g.to_dict()['type'] for g in report.goals]), ('goals', ['𝔹']))

    def test_hole_problems(self):
        # an operand of + has a known type, so the hole there is a goal, not an error
        self.assertEqual(check('f : ℤ → ℤ\nf n ≔ ?h + 1\n').state, 'goals')
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ let x ≔ ?h in x\n'), ['E-HOLE'])
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ (?h : ℤ) + (?h : ℤ)\n'), ['E-DUP'])


class LetBindings(unittest.TestCase):
    def test_a_binding_is_a_known_fact(self):
        src = 'f : (a : ℤ | a ≥ 1) → {z : ℤ | z ≥ 0}\nf a ≔ let m ≔ a − 1 in m\n'
        self.assertEqual(check(src).diags, [])

    def test_let_bound_locals_show_their_definition_in_goals(self):
        src = 'f : (a : ℤ) → ℤ\nf a ≔ let m ≔ a·2 in ?h\n'
        g = check(src).goals[0].to_dict()
        self.assertEqual(g['locals'], [{'name': 'a', 'type': 'ℤ', 'defined_as': None},
                                       {'name': 'm', 'type': 'ℤ', 'defined_as': 'a·2'}])


class Structure(unittest.TestCase):
    def test_plain_type_errors(self):
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ n + ⊤\n'), ['E-TYPE'])
        self.assertEqual(codes('f : ℤ → ℤ\nf ≔ 1\n'), ['E-ARITY'])
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ g n\n'), ['E-UNBOUND'])
        self.assertEqual(codes('f n ≔ 1\n'), ['E-SIG'])
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ g n\ng : ℤ → ℤ\ng n ≔ n\n'), ['E-ORDER'])
        self.assertEqual(codes('f : ℤ\nf ≔ f + 1\n'), ['E-ORDER'])
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ n\nf : ℤ → ℤ\n'), ['E-DUP'])
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ n\ng : ℤ → ℤ\ng n ≔ n\nf n | n > 0 ≔ 1\n'), ['E-ORDER'])
        self.assertEqual(codes('f : ℤ\nf ≔ 1\nf ≔ 2\n'), ['E-TYPE'])

    def test_a_signed_constant_is_not_a_negative_argument(self):
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ n\ng : ℤ → ℤ\ng n ≔ f (−n)\n'), [])

    def test_branches_with_different_types(self):
        self.assertEqual(codes('f : 𝔹 → ℤ\nf b ≔ if b then 1 else ⊤\n'), ['E-TYPE'])

    def test_booleans_in_conditions(self):
        src = '''
imp : 𝔹 → 𝔹 → 𝔹
imp p q ≔ ¬p ∨ q

agree : (p : 𝔹 | p) → (q : 𝔹) → {z : 𝔹 | z = q}
agree p q ≔ p ∧ q
'''
        report = check(src)
        self.assertEqual(report.diags, [])

    def test_parse_errors_are_reported_in_place(self):
        report = check('f : ℤ → ℤ\nf n ≔ n +\n')
        self.assertEqual((report.state, report.diags[0].code, report.diags[0].span.line), ('errors', 'E-PARSE', 2))

    def test_report_shape(self):
        r = check(SIGN).to_dict('sign.ax', 'sha256:abc')
        self.assertEqual((r['state'], r['file'], r['hash'], r['diagnostics'], r['goals']), ('done', 'sign.ax', 'sha256:abc', [], []))
        self.assertIn('Stop editing', r['advice'])
        r = check('f : ℤ → ℤ\nf n | n > 0 ≔ 1\n').to_dict()
        self.assertEqual((r['state'], r['diagnostics'][0]['symbol'], r['diagnostics'][0]['at']['line']), ('errors', 'f', 2))


class RealNumbers(unittest.TestCase):
    def test_an_integer_literal_stands_where_a_real_is_expected(self):
        self.assertEqual(codes('f : (x : ℝ | x > 0) → {y : ℝ | y ≥ 0}\nf x ≔ 2·x\n'), [])
        self.assertEqual(codes('g : (x : ℝ | x > 1) → 𝔹\ng x ≔ x > 1\n'), [])

    def test_an_integer_variable_does_not(self):
        self.assertEqual(codes('f : (n : ℤ) → ℝ\nf n ≔ n\n'), ['E-TYPE'])
        self.assertEqual(codes('f : (n : ℤ) → ℝ\nf n ≔ toReal n\n'), [])

    def test_division_by_a_real_needs_a_condition_and_gets_a_real_example(self):
        d = only('inv : ℝ → ℝ\ninv y ≔ 1.0 / y\n', 'E-COND')
        self.assertEqual(d.fields['needed'], 'y ≠ 0.0')
        self.assertEqual(d.fields['counterexample'], {'y': 0.0})
        self.assertEqual(d.fields['walkthrough'], [{'expr': 'y ≠ 0.0', 'value': False}])
        self.assertEqual(codes('inv : (y : ℝ | y ≠ 0) → ℝ\ninv y ≔ 1.0 / y\n'), [])

    def test_the_sign_of_a_product_follows_from_the_signs_of_its_factors(self):
        self.assertEqual(codes('scale : (w : ℝ | w > 0) → (x : ℝ | x > 0) → {y : ℝ | y > 0}\nscale w x ≔ w·x\n'), [])
        self.assertEqual(codes('sq : ℝ → {r : ℝ | r ≥ 0}\nsq x ≔ x·x\n'), [])

    def test_a_product_with_an_unknown_factor_is_refuted_with_a_real_example(self):
        d = only('scale : (w : ℝ) → (x : ℝ | x > 0) → {y : ℝ | y > 0}\nscale w x ≔ w·x\n', 'E-RESULT')
        self.assertEqual(d.fields['counterexample'], {'w': -1.0, 'x': 1.0})
        self.assertEqual(d.fields['known'], ['x > 0'])
        self.assertEqual(d.fields['walkthrough'], [{'expr': 'w·x', 'value': -1.0}, {'expr': 'w·x > 0', 'value': False}])

    def test_sums_are_brought_to_one_form_before_their_sign_is_read(self):
        # (x + e) − x is seen to be e
        self.assertEqual(codes('step : (x : ℝ) → (e : ℝ | e > 0) → {y : ℝ | y > x}\nstep x e ≔ x + e\n'), [])
        self.assertEqual(codes('q : (d : ℝ | d > 0) → {r : ℝ | r > 0}\nq d ≔ 1.0 / d\n'), [])
        self.assertEqual(codes('g : (n : ℤ | n > 0) → (m : ℤ | m > 0) → {z : ℤ | z > 0}\ng n m ≔ n·m + 1\n'), [])

    def test_what_the_checker_does_not_know(self):
        # no algebra: it cannot see that x·y and y·x are the same term, and it says so
        self.assertEqual(codes('comm : (x : ℝ) → (y : ℝ) → {z : ℝ | z = x·y}\ncomm x y ≔ y·x\n'), ['E-FRAGMENT'])

    def test_a_comparison_float64_gets_wrong_is_pointed_out(self):
        r = check('c : 𝔹\nc ≔ 0.1 + 0.2 = 0.3\n')
        self.assertEqual((r.state, [d.code for d in r.diags]), ('done', ['W-FLOAT']))
        self.assertIn('float64', r.diags[0].message)
        self.assertEqual(codes('c : 𝔹\nc ≔ 0.5 + 0.25 = 0.75\n'), [])

    def test_the_right_side_of_a_conjunction_knows_the_left_one(self):
        # `∧` stops early, so the division is never reached when n ≤ 0
        self.assertEqual(codes('f : (n : ℤ) → 𝔹\nf n ≔ n > 0 ∧ 10 / n > 2\n'), [])
        self.assertEqual(codes('f : (n : ℤ) → 𝔹\nf n ≔ 10 / n > 2 ∧ n > 0\n'), ['E-COND'])
        self.assertEqual(codes('f : (n : ℤ) → 𝔹\nf n ≔ n = 0 ∨ 10 / n > 2\n'), [])


class Sequences(unittest.TestCase):
    def test_the_length_is_part_of_the_type(self):
        d = only('f : Vec 3 ℝ → Vec 2 ℝ\nf v ≔ v\n', 'E-RESULT')
        self.assertEqual(d.fields['needed'], '3 = 2')
        self.assertEqual(d.fields['walkthrough'], [{'expr': '3 = 2', 'value': False}])
        self.assertEqual(codes('f : (n : ℤ) → Vec n ℝ → Vec (n + n) ℝ\nf n v ≔ concat v v\n'), [])

    def test_an_index_needs_its_bounds(self):
        self.assertEqual(codes('head : (n : ℤ | n > 0) → Vec n ℝ → ℝ\nhead n v ≔ v[0]\n'), [])
        d = only('head : (n : ℤ) → Vec n ℝ → ℝ\nhead n v ≔ v[0]\n', 'E-COND')
        self.assertEqual((d.fields['needed'], d.fields['counterexample']), ('0 ≤ 0 ∧ 0 < n', {'n': 0}))

    def test_every_element_of_a_literal_is_checked(self):
        d = only('f : Vec 2 ℝ → Vec 2 {r : ℝ | r > 0}\nf v ≔ ⟨0.0, 1.0⟩\n', 'E-RESULT')
        self.assertIn('`0.0`', d.message)

    def test_a_form_checks_one_element_for_all(self):
        d = only('safe : Vec 3 ℝ → Vec 3 ℝ\nsafe xs ≔ map log xs\n', 'E-COND')
        self.assertEqual(d.fields['needed'], 'xs[j] > 0')
        self.assertIn(d.fields['counterexample'], [{'j': 0}, {'j': 1}, {'j': 2}])   # any element would do
        self.assertEqual(d.fields['known'], ['0 ≤ j', 'j < 3'])
        steps = d.fields['walkthrough']
        self.assertEqual([step['expr'] for step in steps], ['xs[j]', 'xs[j] > 0'])
        self.assertLessEqual(steps[0]['value'], 0.0)        # a value that really fails the condition
        # with the elements known to be positive, the same call is fine
        self.assertEqual(codes('safe : Vec 3 {r : ℝ | r > 0} → Vec 3 ℝ\nsafe xs ≔ map log xs\n'), [])

    def test_zipwith_needs_two_sequences_of_one_length(self):
        d = only('plus : ℝ → ℝ → ℝ\nplus a b ≔ a + b\npair : Vec 3 ℝ → Vec 4 ℝ → Vec 3 ℝ\npair u v ≔ zipWith plus u v\n',
                 'E-COND')
        self.assertEqual(d.fields['needed'], '3 = 4')
        self.assertEqual(d.fields['walkthrough'], [{'expr': '3 = 4', 'value': False}])

    def test_tabulate_gives_the_index_its_bounds(self):
        src = 'f : (i : ℤ | i < 5) → ℝ\nf i ≔ toReal i\nr : Vec 5 ℝ\nr ≔ tabulate 5 f\n'
        self.assertEqual(codes(src), [])
        d = only(src.replace('Vec 5 ℝ\nr ≔ tabulate 5', 'Vec 6 ℝ\nr ≔ tabulate 6'), 'E-COND')
        self.assertEqual((d.fields['needed'], d.fields['counterexample']), ('j < 5', {'j': 5}))
        self.assertEqual(codes('r : Vec 3 ℝ\nr ≔ tabulate (0 − 1) toReal\n')[0], 'E-COND')

    def test_fold_needs_a_function_that_returns_its_accumulators_type(self):
        src = 'inv : ℝ → ℝ → ℤ\ninv a b ≔ round a\ntotal : Vec 3 ℝ → ℝ\ntotal v ≔ fold inv 0.0 v\n'
        self.assertEqual(codes(src), ['E-FRAGMENT'])

    def test_slice_needs_its_bounds(self):
        d = only('f : (n : ℤ) → Vec n ℝ → Vec 1 ℝ\nf n v ≔ slice v 0 1\n', 'E-COND')
        self.assertEqual(d.fields['counterexample'], {'n': 0})
        self.assertEqual(d.fields['walkthrough'], [{'expr': '1 ≤ n', 'value': False}])
        self.assertEqual(codes('f : (n : ℤ | n > 0) → Vec n ℝ → Vec 1 ℝ\nf n v ≔ slice v 0 1\n'), [])

    def test_the_dimensions_of_a_primitive_are_inferred_from_its_arguments(self):
        with open(os.path.join(EXAMPLES, 'attention.ax'), encoding='utf-8') as handle:
            self.assertEqual(codes(handle.read()), [])
        # they may also be written out in full
        self.assertEqual(codes('f : (n : ℤ | n > 0) → Vec n ℝ → Vec n ℝ\nf n v ≔ softmax n v\n'), [])
        # but never half of them, and an argument that is not a sequence gives none
        self.assertEqual(codes('f : (n : ℤ | n > 0) → ℝ\nf n ≔ softmax n\n'), ['E-ARITY'])
        # an integer parameter that is not a length is an ordinary parameter
        self.assertEqual(codes('f : ℤ → ℝ\nf n ≔ toReal n\n'), [])

    def test_shapes_that_do_not_agree_are_a_type_error(self):
        d = only('f : Vec 2 (Vec 3 ℝ) → Vec 2 (Vec 4 ℝ) → Vec 2 (Vec 2 ℝ)\nf q k ≔ matmul q (transpose k)\n', 'E-TYPE')
        self.assertEqual(d.message, 'the shapes of the arguments of `matmul` do not agree: a length would have to be 3 and 4 at the same time')

    def test_a_shorter_sequence_proves_termination(self):
        src = '''\
last : (n : ℤ | n > 0) → Vec n ℝ → ℝ
last n v | n = 1 ≔ v[0]
last n v | n > 1 ≔ last (n − 1) (slice v 1 n)
'''
        self.assertEqual(codes(src), [])
        self.assertEqual(only(src.replace('| n > 1 ≔', '≔'), 'E-COND').fields['counterexample'], {'n': 1})

    def test_a_primitives_result_carries_its_contract(self):
        self.assertEqual(codes('f : (n : ℤ | n > 0) → Vec n ℝ → {z : Vec n ℝ | sum z = 1}\nf n v ≔ softmax v\n'), [])
        self.assertEqual(codes('f : (n : ℤ | n > 0) → Vec n ℝ → {z : Vec n ℝ | sum z = 2}\nf n v ≔ softmax v\n'), ['E-FRAGMENT'])
        # row by row: a refinement on the element type holds for every element
        self.assertEqual(codes('g : (m : ℤ) → (n : ℤ | n > 0) → Vec m (Vec n ℝ) → Vec m {r : Vec n ℝ | sum r = 1}\ng m n x ≔ msoftmax x\n'), [])

    def test_an_element_of_a_bound_sequence_is_not_offered_as_a_counterexample(self):
        # `ys` is `map exp xs`, so its elements are positive; the kernel cannot derive that yet, but
        # it must not claim an input breaks the program either
        d = only('f : (n : ℤ) → Vec n ℝ → {r : ℝ | r > 0}\nf n xs ≔ let ys ≔ map exp xs in ys[0]\n', 'E-FRAGMENT')
        self.assertNotIn('counterexample', d.fields)
        # an element of an input sequence is free, so there it is one
        d = only('g : (n : ℤ | n > 0) → Vec n ℝ → {r : ℝ | r > 0}\ng n xs ≔ xs[0]\n', 'E-RESULT')
        self.assertEqual(d.fields['counterexample'], {'n': 1})
        self.assertLessEqual(d.fields['walkthrough'][0]['value'], 0.0)

    def test_a_sequence_cannot_be_compared_or_negated(self):
        self.assertEqual(codes('f : (n : ℤ) → Vec n ℝ → 𝔹\nf n v ≔ v = v\n'), ['E-TYPE'])
        self.assertEqual(codes('f : (n : ℤ) → Vec n ℝ → Vec n ℝ\nf n v ≔ −v\n'), ['E-TYPE'])


class Primitives(unittest.TestCase):
    def test_the_prelude_is_well_formed(self):
        self.assertEqual(K.check_source('').state, 'done')
        self.assertEqual(len(K.PRELUDE_NAMES), 25)

    def test_a_definition_in_the_file_replaces_a_prelude_primitive(self):
        src = 'abs : ℤ → {z : ℤ | z ≥ 0}\nabs n | n < 0 ≔ −n\nabs n | n ≥ 0 ≔ n\ng : ℤ → ℤ\ng n ≔ abs n\n'
        self.assertEqual(codes(src), [])
        # and it is then the file's signature that is checked against
        self.assertEqual(only('abs : ℤ → {z : ℤ | z > 0}\nabs n ≔ n\n', 'E-RESULT').fields['counterexample'], {'n': 0})

    def test_a_signature_that_replaces_a_primitive_leaves_nothing_to_call(self):
        d = only('sum : (n : ℤ) → Vec n ℝ → ℝ\nf : Vec 3 ℝ → ℝ\nf v ≔ sum v\n', 'E-ORDER')
        self.assertIn('never defined', d.message)
        # declared as a primitive instead, the backend's implementation stays, under the new contract
        r = check('prim sum : (n : ℤ) → Vec n {r : ℝ | r ≥ 0} → {r : ℝ | r ≥ 0}\nf : Vec 3 {r : ℝ | r ≥ 0} → {r : ℝ | r ≥ 0}\nf v ≔ sum v\n')
        self.assertEqual((r.state, r.to_dict()['assumed']), ('done', ['sum']))

    def test_a_chain_of_contracts_needs_a_split_on_a_call(self):
        # `mean_square ≥ 0` and `e > 0` give `mean_square + e > 0`: the sign of the call is not settled,
        # so it is split on (positive or zero), and both cases give a positive sum
        src = '''\
sq : ℝ → {r : ℝ | r ≥ 0}
sq x ≔ x·x
prim total : (n : ℤ) → Vec n {r : ℝ | r ≥ 0} → {r : ℝ | r ≥ 0}
ms : (n : ℤ | n > 0) → Vec n ℝ → {r : ℝ | r ≥ 0}
ms n x ≔ total (map sq x) / toRealPos n
inv : (n : ℤ | n > 0) → (e : ℝ | e > 0) → Vec n ℝ → {r : ℝ | r > 0}
inv n e x ≔ rsqrt (ms n x + e)
'''
        self.assertEqual(codes(src), [])

    def test_a_primitive_is_not_defined_by_clauses_and_a_form_is_not_declared(self):
        self.assertEqual(codes('exp x ≔ x\n')[0], 'E-ORDER')
        self.assertEqual(only('map : ℤ → ℤ\n', 'E-DUP').message, '`map` is a form of the language and cannot be declared again here. Use another name.')
        self.assertEqual(codes('f : ℤ → ℤ\nf n ≔ map\n'), ['E-TYPE'])

    def test_a_primitive_of_the_file_is_reported_as_assumed(self):
        r = check('prim gelu : ℝ → ℝ\nlayer : ℝ → ℝ\nlayer x ≔ gelu x\n')
        self.assertEqual((r.state, r.to_dict()['assumed']), ('done', ['gelu']))

    def test_a_type_may_call_a_primitive_but_not_a_function(self):
        self.assertEqual(codes('f : (v : Vec 3 ℝ | min v ≥ 0) → ℝ\nf v ≔ min v\n'), [])
        d = only('h : ℤ → ℤ\nf : (n : ℤ | h n > 0) → ℤ\nf n ≔ n\n', 'E-TYPE')
        self.assertIn('`h` in a type is not bound here', d.message)

    def test_a_condition_inside_a_type_must_hold_for_every_value_of_its_binder(self):
        d = only('f : (n : ℤ | 10 / n > 0) → ℤ\nf n ≔ n\n', 'E-TYPE')
        self.assertEqual(d.message, 'the condition of a refinement cannot be evaluated for every value it may meet: '
                                    '`10 / n` needs `n ≠ 0`, and that does not follow from what is known here.')
        self.assertEqual(codes('f : (n : ℤ | n > 0 ∧ 10 / n > 0) → ℤ\nf n ≔ n\n'), [])


def only_report(report: K.Report, code: str) -> K.Diag:
    found = [d for d in report.diags if d.code == code]
    assert len(found) == 1, (code, [d.code for d in report.diags])
    return found[0]


if __name__ == '__main__':
    unittest.main()
