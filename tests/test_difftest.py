"""Differential testing.

`aleth test` draws inputs the proof allows and compares what the implementations compute.  These
tests fix what that rests on: the sampled inputs really are admissible; the emulated float32 is
IEEE single precision, operation by operation; a wrong implementation is caught with an input that
can be run again; and a condition the kernel proved over the real numbers is shown failing where
float arithmetic breaks it, with the input that breaks it.
"""
import json
import math
import operator
import os
import random
import struct
import tempfile
import unittest

from aleth import difftest as T
from aleth import eval as E
from aleth import helpers as H
from aleth import kernel as K
from tests.test_cli import EXAMPLES, call


def read(name):
    with open(os.path.join(EXAMPLES, name), encoding='utf-8') as handle:
        return handle.read()


ATTENTION, MLP = read('attention.ax'), read('mlp.ax')

# An implementation written by hand, as a scientist's own code would be: attention with the
# 1/sqrt(d_k) scaling left out, which is the classic mistake.
WRONG_ATTENTION = '''\
import math


def attend(T, D, q, k, v):
    scores = [[sum(a * b for a, b in zip(row, col)) for col in zip(*k)] for row in q]
    out = []
    for row in scores:
        top = max(row)
        e = [math.exp(x - top) for x in row]
        weights = [x / sum(e) for x in e]
        out.append([sum(w * x for w, x in zip(weights, col)) for col in zip(*v)])
    return out
'''

# A two-layer perceptron written by hand, differently from the generated code, and right.
MLP_BY_HAND = '''\
def mlp(D, H, C, w1, b1, w2, b2, x):
    hidden = [max(0.0, sum(w * v for w, v in zip(row, x)) + b) for row, b in zip(w1, b1)]
    return [sum(w * h for w, h in zip(row, hidden)) + b for row, b in zip(w2, b2)]
'''


def f32(x):
    """The true float32 nearest to `x`, with overflow to infinity."""
    try:
        return struct.unpack('<f', struct.pack('<f', x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


class Workspace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write(text)
        return path


class SinglePrecision(unittest.TestCase):
    def test_every_operation_is_rounded_to_float32(self):
        pairs = [(0.1, 0.2), (1.0, 3.0), (16777216.0, 1.0), (88.5, 1.5), (-3.0, 7.0), (2.5, 0.5), (0.3, 0.1)]
        for a, b in pairs:
            for symbol, compute in (('add', operator.add), ('sub', operator.sub), ('mul', operator.mul),
                                    ('truediv', operator.truediv)):
                with self.subTest(a=a, b=b, op=symbol):
                    x, y = T.Single(a), T.Single(b)
                    self.assertEqual(getattr(x, '__%s__' % symbol)(y), f32(compute(f32(a), f32(b))))

    def test_what_single_precision_loses(self):
        self.assertEqual(T.Single(16777216.0) + T.Single(1.0), 16777216.0)        # two and a quarter digits fewer
        self.assertEqual(T.Single(0.1) + T.Single(0.2), 0.30000001192092896)
        self.assertEqual(T.Single(1e-30) * T.Single(1e-30), 0.0)                   # underflow (1e-40 is still a float32)
        self.assertEqual(T.Single(1e30) * T.Single(1e30), math.inf)                # overflow
        self.assertEqual(T.Single(89.0) * T.Single(1.0), 89.0)
        self.assertEqual(T.Single(0.1), 0.10000000149011612)

    def test_division_by_zero_as_ieee_754_has_it(self):
        zero = T.Single(0.0)
        self.assertEqual(T.Single(1.0) / zero, math.inf)
        self.assertEqual(T.Single(-1.0) / zero, -math.inf)
        self.assertEqual(T.Single(1.0) / -zero, -math.inf)                          # -zero is the sign of a zero divisor
        self.assertNotEqual(T.Single(0.0) / zero, T.Single(0.0) / zero)            # not a number
        self.assertEqual(T.Single(1.0) / T.Single(-0.0), -math.inf)
        self.assertEqual(2.0 / zero, math.inf)                                      # a plain float on the left

    def test_it_works_with_ints_plain_floats_and_the_builtins(self):
        x = T.Single(0.1)
        self.assertIsInstance(x, float)
        self.assertIsInstance(0 + x, T.Single)                                       # `sum` starts from an int
        self.assertIsInstance(1 - x, T.Single)
        self.assertIsInstance(3 * x, T.Single)
        self.assertIsInstance(0.5 / x, T.Single)
        acc = T.Single(0.0)
        for _ in range(10):
            acc = acc + x
        self.assertEqual(sum([T.Single(0.1)] * 10), acc)
        self.assertNotEqual(acc, 1.0)
        self.assertEqual(abs(T.Single(-1.5)), 1.5)
        self.assertEqual(-T.Single(2.0), -2.0)
        self.assertEqual(max([T.Single(1.0), T.Single(2.0), T.Single(1.5)]), 2.0)
        self.assertEqual(min([T.Single(1.0), T.Single(2.0)]), 1.0)
        self.assertLess(T.Single(0.5), 1)
        self.assertEqual(T.Single(3), 3.0)
        self.assertEqual(json.dumps(T.Single(0.5)), '0.5')
        self.assertEqual(float(T.Single(0.1)), f32(0.1))

    def test_the_interpreter_in_single_precision(self):
        src = 'h : ℝ → ℝ\nh x ≔ x·0.1 + exp (0.0 − x)\n'
        report = K.check_source(src)
        self.assertEqual(report.state, 'done')
        self.assertEqual(E.run(report, 'h', [0.3])[0], 0.3 * 0.1 + math.exp(-0.3))
        with T.single_precision():
            value = E.run(report, 'h', [T.Single(0.3)])[0]
            self.assertIsNot(E.PRIMS['exp'], math.exp)
        expected = T.Single(T.Single(0.3) * T.Single(0.1)) + T.Single(math.exp(float(T.Single(0.0) - T.Single(0.3))))
        self.assertEqual(value, expected)
        self.assertNotEqual(value, E.run(report, 'h', [0.3])[0])

    def test_the_primitives_are_put_back_even_when_the_run_fails(self):
        before = dict(E.PRIMS)
        with self.assertRaises(ZeroDivisionError):
            with T.single_precision():
                raise ZeroDivisionError
        self.assertEqual({k: id(v) for k, v in E.PRIMS.items()}, {k: id(v) for k, v in before.items()})
        self.assertEqual(len(T.SINGLE_PRIMS), len(E.PRIMS))

    def test_every_primitive_of_the_runtime_has_a_single_precision_twin(self):
        for name, function in E.PRIMS.items():
            twin = T.SINGLE_PRIMS[name]
            if getattr(function, '__module__', None) == 'math':
                self.assertIsNot(twin, function)
            self.assertTrue(callable(twin), name)


class WritingInputs(unittest.TestCase):
    def test_a_value_is_written_as_aleth_run_reads_it(self):
        self.assertEqual(T.aleth_text([2, -0.5, 1e-20, [1.0, 0.0], True, 'a']), '⟨2, −0.5, 0.00000000000000000001, ⟨1.0, 0.0⟩, ⊤, "a"⟩')
        self.assertEqual(T.aleth_text(math.inf), '∞')
        self.assertEqual(T.aleth_text(-math.inf), '−∞')
        self.assertEqual(T.aleth_text(math.nan), 'not-a-number')
        self.assertEqual(T.aleth_text(100.0), '100.0')
        for text in ('∞', 'not-a-number', '0.00000000000000000001'):
            self.assertNotIn('e', text.lower().replace('not-a-number', ''))

    def test_every_sampled_argument_reads_back_unchanged(self):
        rng = random.Random(11)
        for name, function in (('attention.ax', 'attend'), ('mlp.ax', 'mlp'), ('rmsnorm.ax', 'rmsnorm'), ('sign.ax', 'sign')):
            report = K.check_source(read(name))
            for _ in range(40):
                args, _ = T.arguments(report, function, rng, 4)
                self.assertEqual([H.parse_argument(T.aleth_text(a)) for a in args], args, (name, args))

    def test_the_command_for_an_input(self):
        q = [[1.0, 0.0], [0.0, 1.0]]
        self.assertEqual(T.command('examples/attention.ax', 'attend', [2, 2, q, q, [[1.0, 2.0], [3.0, 4.0]]]),
                         "aleth run examples/attention.ax attend -- 2 2 '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' "
                         "'⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨⟨1.0, 2.0⟩, ⟨3.0, 4.0⟩⟩'")
        self.assertEqual(T.command('p.ax', 'f', [-5, 1e30]), 'aleth run p.ax f -- -5 1000000000000000000000000000000.0')

    def test_compare(self):
        def exact(reference, got):
            return T.compare(reference, got, 0.0, 0.0)
        self.assertEqual(T.compare(1.0, 1.0 + 5e-10, 1e-9, 0.0)[0], True)
        self.assertAlmostEqual(T.compare(1.0, 1.0 + 5e-10, 1e-9, 0.0)[1], 5e-10)
        self.assertEqual(T.compare(1.0, 1.0 + 5e-9, 1e-9, 0.0)[0], False)
        self.assertEqual(T.compare(0.0, 1e-12, 0.0, 1e-9), (True, 1e-12, math.inf))     # relative to zero there is none
        self.assertEqual(exact([1.0], [1.0, 2.0]), (False, math.inf, math.inf))
        self.assertEqual(exact([1.0], 1.0), (False, math.inf, math.inf))
        self.assertEqual(exact([1.0, [2.0, 3.0]], [1.0, [2.5, 3.0]]), (False, 0.5, 0.25))
        self.assertEqual(exact([1.0, [2.0, 3.0]], [1.0, [2.0, 3.0]]), (True, 0.0, 0.0))
        self.assertEqual(exact(math.nan, math.nan), (True, 0.0, 0.0))
        self.assertEqual(exact(math.nan, 0.0)[0], False)
        self.assertEqual(exact(math.inf, math.inf), (True, 0.0, 0.0))
        self.assertEqual(exact(math.inf, 1.0), (False, math.inf, math.inf))
        self.assertEqual(exact(math.inf, -math.inf)[0], False)
        self.assertEqual(exact(3, 3.0), (True, 0.0, 0.0))
        self.assertEqual(exact(True, True), (True, 0.0, 0.0))
        self.assertEqual(exact(1.0, ValueError('x'))[0], False)
        self.assertEqual(exact([1.0], ValueError('x'))[0], False)


class Sampling(unittest.TestCase):
    EXAMPLES = [('attention.ax', 'attend'), ('mlp.ax', 'mlp'), ('rmsnorm.ax', 'rmsnorm'), ('clamp.ax', 'clamp'),
                ('sign.ax', 'sign'), ('fact.ax', 'fact'), ('hyper.ax', 'head_dim')]

    def admissible(self, report, name, args):
        params, _ = K.flatten(report.sigs[name])
        env = {}
        for (pname, tau), value in zip(params, args):
            self.assertIsNone(E.conforms(value, tau, env, report), (name, args))
            if pname is not None:
                env[pname] = value
        _, why = None, None
        try:
            E.run(report, name, args)
        except E.Fault as err:
            self.fail('an input the sampler accepted was refused by `run`: %s' % err.message)

    def test_every_sampled_input_is_admissible_and_within_the_size(self):
        rng = random.Random(5)
        for name, function in self.EXAMPLES:
            report = K.check_source(read(name))
            for _ in range(150):
                args, result = T.arguments(report, function, rng, 5)

                def sized(v):
                    return 0 if not isinstance(v, list) else max(len(v), max([sized(x) for x in v] or [0]))
                self.assertLessEqual(max([sized(a) for a in args] or [0]), 5, (name, args))
                self.admissible(report, function, args)
                self.assertTrue(result is not None)

    def test_the_seed_decides_the_inputs(self):
        report = K.check_source(ATTENTION)
        def drawn(seed):
            rng = random.Random(seed)
            return [T.arguments(report, 'attend', rng, 4)[0] for _ in range(20)]
        first, again, other = drawn(3), drawn(3), drawn(4)
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)
        self.assertGreater(len({json.dumps(a) for a in first + other}), 20)          # not one input drawn again and again

    def test_a_condition_that_mentions_a_parameter_without_a_value_yet(self):
        # `clamp`'s third parameter must satisfy `lo ≤ hi`, and `hi` is drawn just before it
        report = K.check_source(read('clamp.ax'))
        rng = random.Random(1)
        for _ in range(600):
            args, _ = T.arguments(report, 'clamp', rng, 5)
            self.assertLessEqual(args[2], args[1])

    def test_what_cannot_be_sampled_is_said(self):
        report = K.check_source('big : (n : ℤ | n > 1000) → Vec n ℝ → ℝ\nbig n v ≔ sum v\n')
        with self.assertRaises(T.Unsampleable) as caught:
            T.arguments(report, 'big', random.Random(1), 5)
        self.assertEqual(caught.exception.name, 'n')
        self.assertIn('at most 5 elements', str(caught.exception))
        self.assertIn('`--size`', str(caught.exception))

    def test_a_pinned_input_is_checked_before_it_is_used(self):
        report = K.check_source(ATTENTION)
        q = [[1.0, 0.0], [0.0, 1.0]]
        good = T.fixed_inputs(['[2, 2, [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 2.0], [3.0, 4.0]]]'], report, 'attend')
        self.assertEqual(good, [([2, 2, q, q, [[1.0, 2.0], [3.0, 4.0]]], K.flatten(report.sigs['attend'])[1])])
        for text in ('[2, 2]', '[0, 2, [[1.0]], [[0.0]], [[2.0]]]', '[2, 2, [[1.0, 0.0]], [[0.0]], [[2.0, 3.0]]]',
                     '[2, 2, [[1.0, 0.0]], [[0.0, 1.0]], [[2.0, 3.0]]]', '2 2', 'x'):
            with self.subTest(text=text), self.assertRaises(H.Refused) as caught:
                T.fixed_inputs([text], report, 'attend')
            self.assertEqual(caught.exception.code, 'E-INPUT')


class DifferentialTest(Workspace):
    def test_the_generated_code_agrees_with_the_interpreter_exactly(self):
        for name, function in Sampling.EXAMPLES:
            with self.subTest(name=name):
                out = T.test(os.path.join(EXAMPLES, name), function, cases=40, seed=7)
                self.assertEqual((out['state'], out['cases']), ('done', 40))
                for title in ('python', 'python-checked'):
                    self.assertEqual((out['candidates'][title]['status'], out['candidates'][title]['max_abs_error']), ('agree', 0.0))
                self.assertEqual(out['candidates']['float32']['status'], 'holds')
                # the arithmetic may be reported; an implementation never is, when they agree
                self.assertTrue(all(w['code'] == 'W-FLOAT' for w in out['warnings']), out['warnings'])

    def test_torch_is_run_only_where_it_is_installed(self):
        out = T.test(os.path.join(EXAMPLES, 'attention.ax'), 'attend', cases=5)
        torch = out['candidates']['torch']
        if T.torch_module() is None:
            self.assertEqual((torch['status'], torch['message'].startswith('PyTorch is not installed')), ('skipped', True))
        else:
            self.assertEqual(torch['status'], 'agree')

    def test_a_wrong_implementation_is_caught_with_an_input_that_runs_again(self):
        path = self.write('attention.ax', ATTENTION)
        wrong = self.write('wrong.py', WRONG_ATTENTION)
        out = T.test(path, 'attend', cases=100, seed=2, impl=wrong)
        self.assertEqual((out['state'], out['candidates']['impl']['status']), ('errors', 'disagree'))
        self.assertEqual((out['candidates']['impl']['path'], out['candidates']['impl']['name']), (wrong, 'attend'))
        case = out['counterexample']
        self.assertEqual(case['candidate'], 'impl')
        self.assertNotEqual(case['value'], case['reference'])
        report = K.check_source(ATTENTION)
        self.assertEqual(E.run(report, 'attend', case['arguments'])[0], case['reference'])     # the reference is real
        space: dict = {}
        exec(compile(WRONG_ATTENTION, '<wrong>', 'exec'), space)
        self.assertEqual(space['attend'](*case['arguments']), case['value'])                    # and so is the failure
        # the text written for it is a command, and the command reproduces the reference
        status, ran = call('run', path, 'attend', '--', *[T.aleth_text(a) for a in case['arguments']])
        self.assertEqual((status, ran['state'], ran['result']), (0, 'ran', case['reference']))
        self.assertEqual(case['command'], 'aleth run %s attend -- %s' % (
            path, ' '.join(T.shell(T.aleth_text(a)) for a in case['arguments'])))
        # every implementation that was not at fault still agrees
        self.assertEqual(out['candidates']['python']['status'], 'agree')
        self.assertEqual(out['advice'], 'impl disagrees with the reference on an input the proof allows. Run the counterexample '
                                       'with `aleth run` and read it.')

    def test_a_transcription_is_checked_against_the_code_it_came_from(self):
        """Code in, equations out: the program transcribed from this code computes the same function."""
        path = self.write('mlp.ax', MLP)
        by_hand = self.write('by_hand.py', MLP_BY_HAND)
        out = T.test(path, 'mlp', cases=150, seed=9, impl=by_hand + ':mlp')
        self.assertEqual((out['state'], out['candidates']['impl']['status'], out['candidates']['impl']['max_abs_error']),
                         ('done', 'agree', 0.0))
        self.assertEqual(out['counterexample'], None)

    def test_an_implementation_that_raises_is_reported_not_crashed(self):
        path = self.write('mlp.ax', MLP)
        broken = self.write('broken.py', 'def mlp(*args):\n    return args[0] / 0\n')
        out = T.test(path, 'mlp', cases=3, impl=broken)
        self.assertEqual(out['state'], 'errors')
        self.assertTrue(out['counterexample']['value'].startswith('ZeroDivisionError:'), out['counterexample']['value'])

    def test_where_float64_breaks_a_condition_the_kernel_proved(self):
        # `exp` has the contract `r > 0`, and the checker relies on it.  In float64, exp(-800) is exactly 0.
        path = self.write('exp.ax', 'f : ℝ → {r : ℝ | r > 0}\nf x ≔ exp x\n')
        out = T.test(path, 'f', cases=0, inputs=['[-800.0]'])
        self.assertEqual(out['state'], 'done')                     # the implementations agree: the arithmetic is what fails
        self.assertEqual(out['cases'], 1)
        self.assertEqual(E.run(K.check_source('f : ℝ → {r : ℝ | r > 0}\nf x ≔ exp x\n'), 'f', [-800.0])[0], 0.0)
        checked = out['candidates']['python-checked']
        self.assertEqual((checked['status'], checked['failures'], checked['cases']), ('failed', 1, 1))
        self.assertEqual(out['failed conditions'], [{'command': 'aleth run %s f -- −800.0' % path,
                                                     'message': 'the result of `f` must satisfy r > 0', 'result': 0.0}])
        self.assertEqual(out['candidates']['float32']['status'], 'violated')
        self.assertEqual([w['code'] for w in out['warnings']], ['W-FLOAT', 'W-FLOAT'])
        self.assertIn('did not hold in float64 on 1 of 1 inputs', out['warnings'][0]['message'])
        self.assertIn('false in float32', out['warnings'][1]['message'])

    def test_where_float32_underflows_and_float64_does_not(self):
        path = self.write('product.ax', 'g : (x : ℝ | x > 0) → (y : ℝ | y > 0) → {r : ℝ | r > 0}\ng x y ≔ x·y\n')
        out = T.test(path, 'g', cases=0, inputs=['[1e-30, 1e-30]'])
        self.assertEqual(out['candidates']['python-checked']['status'], 'agree')          # 1e-60 is a float64
        self.assertEqual(out['candidates']['float32']['violations'], 1)
        self.assertEqual(out['violations'][0]['why'], 'it does not satisfy `r > 0`')
        self.assertAlmostEqual(out['violations'][0]['result'], 1e-60)                # a float64
        self.assertEqual(out['violations'][0]['result in float32'], 0.0)             # not a float32
        self.assertEqual([w['code'] for w in out['warnings']], ['W-FLOAT'])

    def test_ordinary_inputs_break_nothing(self):
        path = self.write('product.ax', 'g : (x : ℝ | x > 0) → (y : ℝ | y > 0) → {r : ℝ | r > 0}\ng x y ≔ x·y\n')
        out = T.test(path, 'g', cases=300, seed=1)
        self.assertEqual((out['state'], out['candidates']['float32']['status'], out['warnings']), ('done', 'holds', []))
        self.assertLess(out['candidates']['float32']['max_rel_error'], 1e-6)

    def test_nothing_is_tested_before_the_program_is_proved(self):
        out = T.test(os.path.join(EXAMPLES, 'holes.ax'), 'succ', cases=3)
        self.assertEqual((out['state'], out['diagnostics']), ('goals', []))
        self.assertEqual(out['message'], 'nothing is tested: a program is run only once its report says `done`.')
        self.assertNotIn('candidates', out)
        with self.assertRaises(H.Refused) as caught:
            T.test(os.path.join(EXAMPLES, 'sign.ax'), 'magnitude', cases=3)
        self.assertEqual((caught.exception.code, caught.exception.message), ('E-FUNCTION', 'nothing is named `magnitude`'))

    def test_a_program_the_backend_cannot_translate_is_refused(self):
        path = self.write('contract.ax', 'prim mystery : ℝ → ℝ\nf : ℝ → ℝ\nf x ≔ mystery x\n')
        with self.assertRaises(H.Refused) as caught:
            T.test(path, 'f', cases=2)
        self.assertEqual(caught.exception.code, 'E-EMIT')
        self.assertIn('`mystery` is only a contract declared in this file', caught.exception.message)

    def test_an_implementation_that_is_not_there(self):
        path = self.write('sign.ax', read('sign.ax'))
        with self.assertRaises(H.Refused) as caught:
            T.test(path, 'sign', cases=2, impl=os.path.join(self.dir, 'missing.py'))
        self.assertEqual(caught.exception.code, 'E-IMPL')
        plain = self.write('plain.py', 'x = 1\n')
        with self.assertRaises(H.Refused) as caught:
            T.test(path, 'sign', cases=2, impl=plain)
        self.assertEqual(caught.exception.message, '`%s` does not define a function `sign`' % plain)

    def test_no_input_outlives_the_clock(self):
        out = T.test(os.path.join(EXAMPLES, 'ack.ax'), 'ack', cases=12, seconds=1.0, per_case=0.2)
        self.assertEqual(out['state'], 'done')
        self.assertLess(out['seconds'], 6.0)
        self.assertTrue(any(w['code'] == 'W-RUN' and 'took longer than 0.2 seconds' in w['message'] for w in out['warnings'])
                        or out['stopped'])


class TestCommand(Workspace):
    def test_exit_status_and_report(self):
        path = os.path.join(EXAMPLES, 'attention.ax')
        status, out = call('test', path, 'attend', '--cases', '20', '--seed', '4')
        self.assertEqual((status, out['state'], out['function'], out['cases'], out['hash']), (0, 'done', 'attend', 20, 'sha256:9346c226d209cbee'))
        self.assertEqual(sorted(out['candidates']), ['float32', 'python', 'python-checked', 'torch'])
        self.assertEqual((out['counterexample'], out['stopped']), (None, ''))
        self.assertTrue(all(w['code'] == 'W-FLOAT' for w in out['warnings']))
        self.assertEqual(out['advice'], '20 admissible inputs; every implementation that ran agrees with the reference.')
        status, out = call('test', os.path.join(EXAMPLES, 'holes.ax'), 'succ')
        self.assertEqual((status, out['state']), (3, 'goals'))

    def test_a_disagreement_exits_with_the_status_of_errors(self):
        path = self.write('attention.ax', ATTENTION)
        status, out = call('test', path, 'attend', '--impl', self.write('wrong.py', WRONG_ATTENTION))
        self.assertEqual((status, out['state']), (2, 'errors'))
        self.assertEqual(out['counterexample']['candidate'], 'impl')

    def test_a_pinned_input_on_the_command_line(self):
        path = self.write('exp.ax', 'f : ℝ → {r : ℝ | r > 0}\nf x ≔ exp x\n')
        status, out = call('test', path, 'f', '--cases', '0', '--input', '[-800.0]')
        self.assertEqual((status, out['cases'], out['given']), (0, 1, [[-800.0]]))
        status, out = call('test', path, 'f', '--cases', '0', '--input', '[0.0, 1.0]')
        self.assertEqual((status, out['state'], out['code']), (1, 'refused', 'E-INPUT'))

    def test_what_cannot_be_sampled_is_a_refusal(self):
        path = self.write('big.ax', 'big : (n : ℤ | n > 1000) → Vec n ℝ → ℝ\nbig n v ≔ sum v\n')
        status, out = call('test', path, 'big', '--cases', '2')
        self.assertEqual((status, out['state'], out['code']), (1, 'refused', 'E-SAMPLE'))

    def test_a_program_the_backend_cannot_translate(self):
        path = self.write('contract.ax', 'prim mystery : ℝ → ℝ\nf : ℝ → ℝ\nf x ≔ mystery x\n')
        status, out = call('test', path, 'f', '--cases', '2')
        self.assertEqual((status, out['state'], out['code']), (1, 'refused', 'E-EMIT'))


if __name__ == '__main__':
    unittest.main()
