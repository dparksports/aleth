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
TORCH_CALLS = {'abs', 'exp', 'log', 'sqrt', 'rsqrt', 'sigmoid', 'tanh', 'relu', 'tensor', 'softmax', 'stack', 'cat'}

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


def generated(src, lang='python'):
    report = K.check_source(src)
    return report, Em.emit(report, lang, source='test.ax')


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
        self.assertEqual(code.rstrip('\n').split('\n')[-6:], [
            'def sign(n):',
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
        for title, src, name, inputs in PROGRAMS:
            report = K.check_source(src)
            code = Em.emit(report, 'torch', 'test.ax')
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


if __name__ == '__main__':
    unittest.main()
