"""Code generation.

The Python backend is compared with the interpreter on the same inputs, result for result: the two
must agree exactly, since the primitives are the same functions.  The PyTorch backend can only be
checked without PyTorch: that it is valid Python, that every name it uses is defined, and that it
asks of `torch` only calls that exist.
"""
import ast
import builtins
import os
import tempfile
import unittest

from aleth import emit as Em
from aleth import eval as E
from aleth import helpers as H
from aleth import kernel as K
from tests.test_cli import call

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TORCH_CALLS = {'abs', 'all', 'exp', 'log', 'sqrt', 'rsqrt', 'sigmoid', 'tanh', 'relu', 'tensor', 'softmax', 'stack', 'cat'}

with open(os.path.join(ROOT, 'examples', 'attention.ax'), encoding='utf-8') as _handle:
    ATTENTION = _handle.read()

FORMS = '''\
plus : ℝ → ℝ → ℝ
plus a b ≔ a + b
times : ℝ → ℝ → ℝ
times a b ≔ a·b
sq : ℝ → ℝ
sq x ≔ x·x
squares : (n : ℤ) → Vec n ℝ → Vec n ℝ
squares n v ≔ map sq v
both : (n : ℤ | n > 0) → Vec n ℝ → Vec n ℝ → Vec (n + n) ℝ
both n u v ≔ concat (zipWith times u v) (map sq v)
running : (n : ℤ | n > 0) → Vec n ℝ → ℝ
running n v ≔ fold plus (sum (slice v 0 1)) (slice v 1 n)
ramp : (n : ℤ | n > 0) → Vec n ℝ
ramp n ≔ tabulate n toReal
pick : (n : ℤ | n > 1) → Vec n ℝ → ℝ
pick n v ≔ v[n − 1]
'''

# (title, program, function, [inputs]): each program must say `done`
PROGRAMS = [
    ('sign', 'sign : ℤ → ℤ\nsign n | n < 0 ≔ −1\nsign n | n = 0 ≔ 0\nsign n ≔ 1\n',
     'sign', [[-5], [0], [7]]),
    ('division', 'f : (a : ℤ) → (b : ℤ | b ≠ 0) → ℤ\nf a b ≔ a / b + a mod b\n',
     'f', [[7, 2], [-7, 2], [7, -2], [-7, -2]]),
    ('reals', 'g : (x : ℝ) → (y : ℝ | y ≠ 0) → ℝ\ng x y ≔ if x > 0.0 then x / y else −x·2.0\n',
     'g', [[0.5, 2.0], [-1.5, 0.5], [0.0, 3.0]]),
    ('let', 'h : ℤ → ℤ\nh n ≔ let m ≔ n·2 in m + 1\n', 'h', [[3], [-4]]),
    ('recursion', 'fact : ℤ → ℤ\nfact n | n ≤ 1 ≔ 1\nfact n ≔ n·fact (n − 1)\n  decreasing n\n',
     'fact', [[0], [6]]),
    ('a constant', 'k : ℤ\nk ≔ 2 + 3\nuse : ℤ → ℤ\nuse n ≔ n + k\n', 'use', [[10]]),
    ('primitives', 's : (n : ℤ | n > 0) → Vec n ℝ → ℝ\ns n v ≔ sum (map exp v) + min v + max v + norm v\n',
     's', [[3, [0.5, -1.0, 2.0]]]),
    ('softmax', 'p : (n : ℤ | n > 0) → Vec n ℝ → Vec n ℝ\np n v ≔ softmax v\n',
     'p', [[3, [1.0, 2.0, 3.0]], [3, [1000.0, 1000.0, 1000.0]]]),
    ('matrices', '''\
mm : (T : ℤ | T > 0) → (D : ℤ | D > 0) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ) → Vec T (Vec T ℝ)
mm T D q k ≔ matmul q (transpose k)
''', 'mm', [[2, 2, [[1.0, 0.0], [0.0, 1.0]], [[1.0, 2.0], [3.0, 4.0]]]]),
    ('attention', ATTENTION,
     'attend', [[2, 2, [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 2.0], [3.0, 4.0]]]]),
    ('forms', FORMS, 'both', [[3, [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]),
]


def generated(src, lang='python', checked=False):
    report = K.check_source(src)
    return report, Em.emit(report, lang, 'test.ax', text=src, checked=checked)


def example(name):
    with open(os.path.join(ROOT, 'examples', name), encoding='utf-8') as handle:
        return handle.read()


def run_generated(code):
    space: dict = {}
    exec(compile(code, '<generated>', 'exec'), space)
    return space


def write(folder, text):
    """A program written to a new file in `folder`; returns its path."""
    path = os.path.join(folder, 'program%d.ax' % len(os.listdir(folder)))
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(text)
    return path


class PythonBackend(unittest.TestCase):
    def test_same_results_as_the_interpreter(self):
        for title, src, name, inputs in PROGRAMS:
            report = K.check_source(src)
            self.assertEqual(report.state, 'done', (title, [d.message for d in report.diags]))
            space = run_generated(Em.emit(report, 'python', 'test.ax'))
            for args in inputs:
                self.assertEqual(space[name](*args), E.run(report, name, args)[0], (title, args))

    def test_every_form_runs_the_same(self):
        report = K.check_source(FORMS)
        space = run_generated(Em.emit(report, 'python', 'test.ax'))
        for name, args in [('squares', [2, [3.0, -2.0]]), ('running', [3, [1.0, 2.0, 4.0]]),
                           ('running', [1, [5.0]]), ('ramp', [4]), ('pick', [3, [9.0, 8.0, 7.0]])]:
            self.assertEqual(space[name](*args), E.run(report, name, args)[0], (name, args))

    def test_a_user_function_may_be_called_sum(self):
        # the runtime binds what it needs before the program's own names exist
        src = 'sum : ℤ → ℤ → ℤ\nsum a b ≔ a + b\nd : (n : ℤ) → Vec n ℝ → ℝ\nd n v ≔ dot v v + toReal (sum 1 2)\n'
        report = K.check_source(src)
        space = run_generated(Em.emit(report, 'python', 'test.ax'))
        self.assertEqual(space['d'](2, [3.0, 4.0]), E.run(report, 'd', [2, [3.0, 4.0]])[0])
        self.assertEqual(space['d'](2, [3.0, 4.0]), 28.0)          # 3² + 4² + toReal 3

    def test_the_clauses_become_branches_in_order(self):
        src = 'sign : ℤ → ℤ\nsign n | n < 0 ≔ −1\nsign n | n = 0 ≔ 0\nsign n ≔ 1\n'
        _, code = generated(src)
        lines = code.rstrip('\n').split('\n')
        at = lines.index('    """')                       # the end of the docstring
        self.assertEqual(lines[at + 1:], [
            '    if (n < 0):',
            '        return (-1)',
            '    if (n == 0):',
            '        return 0',
            '    return 1'])

    def test_an_input_no_clause_covers_raises_instead_of_guessing(self):
        # the kernel refuses such a program (E-COVER), so this is never emitted for an accepted one.
        # Should it be, the last line makes the gap visible instead of returning a wrong value.
        src = 'f : ℤ → ℤ\nf n | n > 0 ≔ 1\n'
        report = K.check_source(src)
        self.assertEqual([d.code for d in report.diags], ['E-COVER'])
        space = run_generated(Em.Emitter(report, 'python', None).program())
        self.assertEqual(space['f'](3), 1)
        with self.assertRaises(AssertionError):
            space['f'](0)

    def test_only_the_helpers_a_program_uses_are_emitted(self):
        _, code = generated('sign : ℤ → ℤ\nsign n ≔ n\n')
        self.assertIn('def sign(n):', code)
        for absent in ('_matmul', '_PRIMS', '_softmax', 'class _NoMatch'):
            self.assertNotIn(absent, code)


class TorchBackend(unittest.TestCase):
    def test_valid_python_with_every_name_defined(self):
        for checked in (False, True):
            for title, src, name, inputs in PROGRAMS:
                code = generated(src, 'torch', checked)[1]
                self.every_name_defined(code, title)

    def every_name_defined(self, code, title):
        """Valid Python, every name it loads defined somewhere, and only calls of `torch` that exist."""
        tree = ast.parse(code)
        defined = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        defined |= {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        defined |= {a.asname or a.name.split('.')[0] for node in ast.walk(tree)
                    if isinstance(node, (ast.Import, ast.ImportFrom)) for a in node.names}
        local = {a.arg for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.Lambda)) for a in node.args.args}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                self.assertTrue(node.id in defined or node.id in local or node.id in dir(builtins),
                                (title, node.id))
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'torch':
                self.assertIn(node.attr, TORCH_CALLS, (title, node.attr))

    def test_a_literal_becomes_a_tensor_and_a_product_becomes_matmul(self):
        _, code = generated('''\
row : (D : ℤ | D > 0) → Vec D ℝ
row D ≔ tabulate D toReal
m : (D : ℤ | D > 0) → Vec 2 (Vec D ℝ)
m D ≔ matmul ⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩ (mscale 2.0 ⟨row D, row D⟩)
''', 'torch')
        self.assertIn('_vec([_vec([1.0, 0.0]), _vec([0.0, 1.0])])', code)
        self.assertIn('return _matmul(', code)
        self.assertIn('torch.stack(', code)
        compile(code, '<generated>', 'exec')


class EmitCommand(unittest.TestCase):
    def test_code_for_a_finished_program(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write(folder, 'sign : ℤ → ℤ\nsign n ≔ n\n')
            status, out = call('emit', path)
            self.assertEqual((status, out['state'], out['emitted']), (0, 'emitted', True))
            self.assertIn('def sign(n):', out['code'])
            status, out = call('emit', path, '--lang', 'torch')
            self.assertEqual((status, out['lang']), (0, 'torch'))

    def test_nothing_for_an_unfinished_program(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write(folder, 'div : (x : ℤ) → (y : ℤ | y ≠ 0) → ℤ\ndiv x y ≔ x / y\n'
                                'ratio : ℤ → ℤ → ℤ\nratio a b ≔ div a b\n')
            status, out = call('emit', path)
            self.assertEqual((status, out['state'], out['emitted']), (2, 'errors', False))
            self.assertEqual(out['diagnostics'][0]['code'], 'E-COND')
            self.assertNotIn('code', out)
            path = write(folder, 'f : ℤ → ℤ\nf n ≔ ?h\n')
            status, out = call('emit', path)
            self.assertEqual((status, out['state'], out['emitted']), (3, 'goals', False))

    def test_writing_to_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write(folder, 'sign : ℤ → ℤ\nsign n ≔ n\n')
            target = os.path.join(folder, 'sign.py')
            status, out = call('emit', path, '--output', target)
            self.assertEqual((status, out['state'], out['emitted']), (0, 'emitted', True))
            self.assertNotIn('code', out)
            compile(H.read(target), target, 'exec')

    def test_the_checked_build(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write(folder, ATTENTION)
            status, out = call('emit', path)
            self.assertEqual((status, out['checked']), (0, False))
            self.assertNotIn('assert _conforms(', out['code'])
            status, out = call('emit', path, '--checked')
            self.assertEqual((status, out['checked']), (0, True))
            self.assertIn("assert _conforms(q, (T, D)), '`attend`: argument `q` must be of type Vec T (Vec D ℝ)'", out['code'])
            self.assertIn('    %s:4\n' % path, out['code'])             # where the definition is, in the file as given
            self.assertIn('; program sha256:9346c226d209cbee', out['code'])
            target = os.path.join(folder, 'attend.py')
            status, out = call('emit', path, '--checked', '--lang', 'torch', '--output', target)
            self.assertEqual((status, out['checked'], out['lang']), (0, True, 'torch'))
            compile(H.read(target), target, 'exec')

    def test_a_primitive_without_an_implementation_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write(folder, 'prim gelu : ℝ → ℝ\nlayer : ℝ → ℝ\nlayer x ≔ gelu x\n')
            status, out = call('emit', path)
            self.assertEqual((status, out['state'], out['code']), (1, 'refused', 'E-EMIT'))
            self.assertIn('gelu', out['message'])
            # the interpreter refuses to run it too, and the report says what it assumed
            status, out = call('run', path, 'layer', '0.5')
            self.assertEqual((status, out['code']), (1, 'E-RUN'))
            status, out = call('check', path, '--no-memory')
            self.assertEqual((status, out['assumed']), (0, ['gelu']))


class TheCodeNamesItsEquation(unittest.TestCase):
    def test_a_function_carries_its_equation_where_it_is_and_what_it_rests_on(self):
        code = generated(ATTENTION)[1]
        lines = code.split('\n')
        self.assertTrue(lines[0].startswith('# Generated by aleth '))
        self.assertIn('from test.ax (python backend). Real numbers are float64 here; the checker proved the program over the real numbers.', lines[0])
        at = lines.index('def attend(T, D, q, k, v):')
        self.assertEqual(lines[at + 1:at + 8], [
            '    """attend T D q k v ≔ matmul (msoftmax (mscale (rsqrt (toRealPos D)) (matmul q (transpose k)))) v',
            '',
            '    test.ax:4',
            '    needs: T > 0, D > 0',
            '    gives: Vec T (Vec D ℝ)',
            '    trusts: matmul, mscale, msoftmax, rsqrt, toRealPos, transpose',
            '    """'])

    def test_the_comment_above_a_definition_and_every_clause(self):
        src = example('sign.ax')
        lines = generated(src)[1].split('\n')
        at = lines.index('def sign(n):')
        self.assertEqual(lines[at + 1:at + 9], [
            '    """sign n | n < 0 ≔ −1',
            '    sign n | n = 0 ≔ 0',
            '    sign n | n > 0 ≔ 1',
            '',
            '    The sign of an integer: one clause per case.',
            '    The checker proves that the three guards cover every input, and that no clause is unreachable.',
            '',
            '    test.ax:3'])

    def test_a_constant_gets_a_comment_and_what_is_assumed_is_said(self):
        code = generated(example('hyper.ax'))[1]
        self.assertIn('\n# heads ≔ 6 (test.ax, line 4)\nheads = 6\n', code)
        code = generated(example('rmsnorm.ax'))[1]
        self.assertIn('    trusted here (declared in this file): sum\n', code)

    def test_a_docstring_does_not_pull_in_a_helper(self):
        src = '-- only a comment names _matmul and _softmax\nf : ℤ → ℤ\nf n ≔ n\n'
        code = generated(src)[1]
        self.assertNotIn('def _matmul', code)
        self.assertNotIn('def _softmax', code)
        compile(code, '<generated>', 'exec')

    def test_quotes_and_backslashes_in_a_comment_still_compile(self):
        src = '-- says "hello", ' + "'" * 3 + ' and C:\\path\nf : ℤ → ℤ\nf n ≔ n\n'
        space = run_generated(generated(src)[1])
        self.assertTrue(space['f'].__doc__.startswith('f n ≔ n\n\nsays "hello", '))
        self.assertIn('C:\\path', space['f'].__doc__)


class CheckedBuild(unittest.TestCase):
    def build(self, src):
        report = K.check_source(src)
        self.assertEqual(report.state, 'done', [d.message for d in report.diags])
        return report, run_generated(Em.emit(report, 'python', 'test.ax', text=src, checked=True))

    def refused(self, space, name, message, *args):
        with self.assertRaises(AssertionError) as caught:
            space[name](*args)
        self.assertEqual(str(caught.exception), message)

    def test_admissible_inputs_give_the_interpreter_result(self):
        for title, src, name, inputs in PROGRAMS:
            report, space = self.build(src)
            for args in inputs:
                self.assertEqual(space[name](*args), E.run(report, name, args)[0], (title, args))

    def test_an_input_the_proof_excluded_is_refused_and_named(self):
        report, space = self.build(ATTENTION)
        q, v = [[1.0, 0.0], [0.0, 1.0]], [[1.0, 2.0], [3.0, 4.0]]
        self.assertEqual(space['attend'](2, 2, q, q, v), E.run(report, 'attend', [2, 2, q, q, v])[0])
        self.refused(space, 'attend', '`attend`: argument `T` must satisfy T > 0', 0, 2, q, q, v)
        self.refused(space, 'attend', '`attend`: argument `D` must satisfy D > 0', 2, -1, q, q, v)
        self.refused(space, 'attend', '`attend`: argument `q` must be of type Vec T (Vec D ℝ)',
                     2, 2, [[1.0, 0.0, 5.0], [0.0, 1.0]], q, v)           # a row of the wrong width
        self.refused(space, 'attend', '`attend`: argument `v` must be of type Vec T (Vec D ℝ)',
                     2, 2, q, q, [[1.0], [1.0, 2.0]])                     # ragged

    def test_a_condition_on_the_elements_holds_for_every_element(self):
        _, space = self.build('pos : (n : ℤ | n > 0) → Vec n {r : ℝ | r ≥ 0} → ℝ\npos n v ≔ sum v\n')
        self.assertEqual(space['pos'](2, [1.0, 2.0]), 3.0)
        self.refused(space, 'pos', '`pos`: argument `v` must satisfy r ≥ 0', 2, [1.0, -2.0])

    def test_a_condition_on_rows_applies_to_rows_not_to_elements(self):
        _, space = self.build('rows : (m : ℤ | m > 0) → (n : ℤ | n > 0) → Vec m {r : Vec n ℝ | sum r = 1} → ℝ\n'
                              'rows m n a ≔ sum (map sum a)\n')
        self.assertEqual(space['rows'](2, 1, [[1.0], [1.0]]), 2.0)
        self.assertEqual(space['rows'](1, 2, [[0.5, 0.5]]), 1.0)         # each row sums to one; no element does
        self.refused(space, 'rows', '`rows`: argument `a` must satisfy sum r = 1', 1, 2, [[1.0, 1.0]])

    def test_the_result_is_checked_before_it_is_returned(self):
        # proved over the real numbers, and false in float64, where the product underflows to zero
        _, space = self.build('g : (x : ℝ | x > 0) → (y : ℝ | y > 0) → {r : ℝ | r > 0}\ng x y ≔ x·y\n')
        self.assertEqual(space['g'](2.0, 3.0), 6.0)
        self.refused(space, 'g', 'the result of `g` must satisfy r > 0', 1e-200, 1e-200)

    def test_guards_and_constants(self):
        _, space = self.build(example('sign.ax'))
        self.assertEqual([space['sign'](k) for k in (-5, 0, 7)], [-1, 0, 1])
        _, space = self.build(example('hyper.ax'))
        self.assertEqual((space['heads'], space['d_model'], space['head_dim']), (6, 384, 64))


if __name__ == '__main__':
    unittest.main()
