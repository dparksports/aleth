"""Tests for the kernel: which conditions it proves, which it reports, and what it says about them."""
import unittest

from aleth import kernel as K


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

    def test_remainder_by_a_variable_does_not(self):
        # the divisor still needs its own condition first, and then the claim is undecidable
        src = 'f : (n : ℤ) → (k : ℤ) → {z : ℤ | z ≥ n mod k}\nf n k ≔ n\n'
        self.assertEqual(codes(src), ['E-COND', 'E-FRAGMENT'])

    def test_products_of_variables_are_outside_the_fragment(self):
        src = 'sq : ℤ → {z : ℤ | z ≥ 0}\nsq n ≔ n·n\n'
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


def only_report(report: K.Report, code: str) -> K.Diag:
    found = [d for d in report.diags if d.code == code]
    assert len(found) == 1, (code, [d.code for d in report.diags])
    return found[0]


if __name__ == '__main__':
    unittest.main()
