"""The equation sheet.

`show` writes a checked program out as equations, each with what it needs, what it gives and what
it takes on trust.  The card must say what the program says: the needs come from the signature,
the trusted primitives from the bodies (through every definition they call), and the LaTeX must
carry every name and number of the expression it prints, exactly as often as the expression has it.
"""
import collections
import glob
import os
import random
import re
import tempfile
import unittest

from aleth import kernel as K
from aleth import show as Sh
from aleth import syntax as Sx
from tests.test_cli import EXAMPLES, call
from tests.test_signs import int_term, real_term

ATTENTION_PATH = os.path.join(EXAMPLES, 'attention.ax')
MLP_PATH = os.path.join(EXAMPLES, 'mlp.ax')
# Every LaTeX command the documents may use.  All are core LaTeX: no package is needed.
CORE_LATEX = {'mathrm', 'textrm', 'mathtt', 'mathsf', 'mathbb', 'left', 'right', 'langle', 'rangle', 'neg',
              'cdot', 'bmod', 'ne', 'le', 'ge', 'land', 'lor', 'to', 'leftrightarrow', 'begin', 'end',
              'mid', 'quad'}


def read(name):
    with open(os.path.join(EXAMPLES, name), encoding='utf-8') as handle:
        return handle.read()


def sheet(text, name='program.ax'):
    return Sh.sheet(K.check_source(text), name, text)


def card(text, name):
    return next(c for c in sheet(text)['definitions'] if c['name'] == name)


def leaves(e):
    """Every name and literal of an expression, with how often it occurs."""
    out = collections.Counter()
    for part in Sx.walk(e):
        if isinstance(part, Sx.Var):
            out['name', part.name] += 1
        elif isinstance(part, Sx.IntLit):
            out['number', str(part.n)] += 1
        elif isinstance(part, Sx.RealLit):
            out['number', part.text] += 1
        elif isinstance(part, Sx.BoolLit):
            out['literal', 'top' if part.b else 'bot'] += 1
        elif isinstance(part, Sx.Hole):
            out['hole', part.name] += 1
    return out


def _plain(name):
    for ch, tex in sorted(Sh._TEX_SPECIAL.items(), key=lambda kv: -len(kv[1])):
        name = name.replace(tex, ch)
    return name.replace("'", '′')


def printed(text):
    """The same, read back out of LaTeX."""
    out = collections.Counter()
    for name in re.findall(r'\\(?:mathrm|textrm)\{([^{}]*)\}', text):
        out['name', _plain(name)] += 1
    for hole in re.findall(r'\\mathtt\{\?([^{}]*)\}', text):
        out['hole', hole.replace("'", '′')] += 1
    for number in re.findall(r'(?<![A-Za-z_.\-])-?\d+(?:\.\d+)?', text):
        out['number', number] += 1
    for word in re.findall(r'\\(top|bot)', text):
        out['literal', word] += 1
    return out


class Cards(unittest.TestCase):
    def test_a_function_says_what_it_needs_gives_and_trusts(self):
        c = card(read('attention.ax'), 'attend')
        self.assertEqual(c['kind'], 'function')
        self.assertEqual(c['needs'], ['T > 0', 'D > 0'])
        self.assertEqual(c['dimensions'], ['T', 'D'])
        self.assertEqual(c['gives'], {'name': None, 'type': 'Vec T (Vec D ℝ)', 'condition': None})
        self.assertEqual([(p['name'], p['type'], p['condition']) for p in c['parameters']], [
            ('T', 'ℤ', 'T > 0'), ('D', 'ℤ', 'D > 0'), ('q', 'Vec T (Vec D ℝ)', None),
            ('k', 'Vec T (Vec D ℝ)', None), ('v', 'Vec T (Vec D ℝ)', None)])
        self.assertEqual(c['trusts'], ['matmul', 'mscale', 'msoftmax', 'rsqrt', 'toRealPos', 'transpose'])
        self.assertEqual((c['calls'], c['assumed']), ([], []))
        body = 'matmul (msoftmax (mscale (rsqrt (toRealPos D)) (matmul q (transpose k)))) v'
        self.assertEqual([(e['text'], e['guard'], e['body'], e['at']) for e in c['equations']], [(
            'attend T D q k v ≔ ' + body, None, body, {'line': 5, 'col': 1, 'end_line': 5, 'end_col': 95})])
        self.assertEqual(c['at']['line'], 4)
        self.assertEqual(c['diagnostics'], [])

    def test_the_file_opens_with_a_comment(self):
        doc = sheet(read('attention.ax'))
        self.assertEqual(doc['about'], 'Attention(Q, K, V) = softmax(QKᵀ / √d_k) V\n'
                                       'Vaswani et al., "Attention Is All You Need" (2017), equation 1.')
        self.assertEqual(doc['definitions'][0]['comment'], '')          # a blank line separates them

    def test_every_clause_is_an_equation_with_its_guard(self):
        c = card(read('sign.ax'), 'sign')
        self.assertEqual([(e['guard'], e['body']) for e in c['equations']], [('n < 0', '−1'), ('n = 0', '0'), ('n > 0', '1')])
        self.assertEqual(c['equations'][0]['latex'],
                         '\\mathrm{sign}(\\mathrm{n}) = -\\,1 \\quad \\mathsf{if}\\ \\mathrm{n} < 0')
        self.assertEqual((c['trusts'], c['needs']), ([], []))

    def test_a_constant_and_a_result_condition(self):
        c = card(read('hyper.ax'), 'head_dim')
        self.assertEqual(c['kind'], 'constant')
        self.assertEqual((c['parameters'], c['needs'], c['calls']), ([], [], ['d_model', 'heads']))
        self.assertEqual(c['gives'], {'name': 'd', 'type': 'ℤ', 'condition': 'd > 0 ∧ d·heads = d_model'})
        self.assertEqual(c['equations'][0]['text'], 'head_dim ≔ d_model / heads')
        self.assertEqual(c['equations'][0]['latex'], '\\mathrm{head\\_dim} = \\mathrm{d\\_model} / \\mathrm{heads}')

    def test_what_is_taken_on_trust_here(self):
        doc = sheet(read('rmsnorm.ax'))
        declared, mean, rms = doc['definitions'][1:]
        self.assertEqual((declared['name'], declared['kind'], declared['trusted_here']), ('sum', 'primitive', True))
        self.assertEqual(declared['contract'], '(n : ℤ) → Vec n {r : ℝ | r ≥ 0} → {r : ℝ | r ≥ 0}')
        self.assertEqual(declared['equations'], [])
        self.assertEqual((mean['calls'], mean['trusts'], mean['assumed']), (['sq'], ['sum', 'toRealPos'], ['sum']))
        self.assertEqual((mean['needs'], mean['gives']['condition']), (['n > 0'], 'r ≥ 0'))
        # through the definition it calls, `rmsnorm` rests on `sum` as well
        self.assertEqual((rms['trusts'], rms['assumed']), (['rsqrt', 'sum', 'toRealPos', 'vscale'], ['sum']))
        self.assertEqual(rms['needs'], ['n > 0', 'e > 0'])

    def test_goals_and_diagnostics_belong_to_their_definition(self):
        doc = sheet(read('holes.ax'))
        self.assertEqual([(c['name'], c['goals']) for c in doc['definitions']],
                         [('succ', ['next']), ('pick', ['choice']), ('flag', ['mark'])])
        self.assertEqual(doc['definitions'][0]['equations'][0]['latex'], '\\mathrm{succ}(\\mathrm{n}) = \\mathtt{?next}')
        source = read('numbers.ax')
        doc = sheet(source)
        self.assertEqual(doc['state'], 'errors')
        owners = sorted((c['name'], d['code']) for c in doc['definitions'] for d in c['diagnostics'])
        self.assertIn(('kv_heads', 'E-RESULT'), owners)
        self.assertEqual(len(owners), len(K.check_source(source).diags))     # every diagnostic is placed once

    def test_a_program_that_cannot_be_read(self):
        doc = sheet('f : →\n')
        self.assertEqual((doc['state'], doc['definitions']), ('errors', []))


class Latex(unittest.TestCase):
    def test_every_expression_form(self):
        m = '\\mathrm{%s}'
        cases = [
            ('7', '7'), ('0.5', '0.5'), ('⊤', '\\top'), ('⊥', '\\bot'), ('"ab"', '\\mathtt{ab}'),
            ('x', m % 'x'), ('x′', "\\mathrm{x'}"), ('?h', '\\mathtt{?h}'),
            ('(x : ℤ)', '\\left(\\mathrm{x} : \\mathbb{Z}\\right)'),
            ('⟨1.0, x⟩', '\\langle 1.0, \\mathrm{x}\\rangle'), ('v[0]', '\\mathrm{v}_{0}'),
            ('¬p', '\\neg \\mathrm{p}'), ('#v', '\\# \\mathrm{v}'), ('−x', '-\\,\\mathrm{x}'),
            ('a + b', '%s + %s' % (m % 'a', m % 'b')), ('a − b', '%s - %s' % (m % 'a', m % 'b')),
            ('a·b', '%s \\cdot %s' % (m % 'a', m % 'b')), ('a / b', '%s / %s' % (m % 'a', m % 'b')),
            ('a mod b', '%s \\bmod %s' % (m % 'a', m % 'b')),
            ('a = b', '%s = %s' % (m % 'a', m % 'b')), ('a ≠ b', '%s \\ne %s' % (m % 'a', m % 'b')),
            ('a < b', '%s < %s' % (m % 'a', m % 'b')), ('a ≤ b', '%s \\le %s' % (m % 'a', m % 'b')),
            ('a > b', '%s > %s' % (m % 'a', m % 'b')), ('a ≥ b', '%s \\ge %s' % (m % 'a', m % 'b')),
            ('a ∧ b', '%s \\land %s' % (m % 'a', m % 'b')), ('a ∨ b', '%s \\lor %s' % (m % 'a', m % 'b')),
            ('a → b', '%s \\to %s' % (m % 'a', m % 'b')), ('a ↔ b', '%s \\leftrightarrow %s' % (m % 'a', m % 'b')),
            # what is compound is parenthesised where it could be read another way
            ('(a + b)·c', '\\left(\\mathrm{a} + \\mathrm{b}\\right) \\cdot \\mathrm{c}'),
            ('a − (b + c)', '\\mathrm{a} - \\left(\\mathrm{b} + \\mathrm{c}\\right)'),
            ('f a b', '\\mathrm{f}(\\mathrm{a}, \\mathrm{b})'), ('f (a + 1)', '\\mathrm{f}(\\left(\\mathrm{a} + 1\\right))'),
            ('−(a + b)', '-\\,\\left(\\mathrm{a} + \\mathrm{b}\\right)'), ('#(v + w)', '\\# \\left(\\mathrm{v} + \\mathrm{w}\\right)'),
            ('if x > 0.0 then 1.0 else −1.0',
             '\\left\\{\\begin{array}{ll} 1.0 & \\mathsf{if}\\ \\mathrm{x} > 0.0 \\\\ -\\,1.0 & \\mathsf{otherwise} \\end{array}\\right.'),
            ('let m ≔ n·2 in m + 1', '\\mathrm{m} + 1 \\;\\mathsf{where}\\; \\mathrm{m} = \\mathrm{n} \\cdot 2'),
        ]
        for source, expected in cases:
            self.assertEqual(Sh.tex(Sx.parse_expr(source)), expected, source)

    def test_every_type_form(self):
        cases = [
            ('ℤ', '\\mathbb{Z}'), ('ℝ', '\\mathbb{R}'), ('𝔹', '\\mathbb{B}'), ('𝕊', '\\mathbb{S}'),
            ('{x : ℝ | x > 0}', '\\{\\mathrm{x} : \\mathbb{R} \\mid \\mathrm{x} > 0\\}'),
            ('Vec n ℝ', '\\mathrm{Vec}\\, \\mathrm{n}\\, \\mathbb{R}'),
            ('Vec (n + 1) ℝ', '\\mathrm{Vec}\\, \\left(\\mathrm{n} + 1\\right)\\, \\mathbb{R}'),
            ('Vec m (Vec n ℝ)', '\\mathrm{Vec}\\, \\mathrm{m}\\, \\mathrm{Vec}\\, \\mathrm{n}\\, \\mathbb{R}'),
            ('(n : ℤ | n > 0) → Vec n ℝ', '\\left(\\mathrm{n} : \\mathbb{Z} \\mid \\mathrm{n} > 0\\right) \\to \\mathrm{Vec}\\, \\mathrm{n}\\, \\mathbb{R}'),
            # a parameter name the rest of the type does not use is not printed, as in the canonical notation
            ('(c : ℝ) → Vec n ℝ → Vec n ℝ', '\\mathbb{R} \\to \\mathrm{Vec}\\, \\mathrm{n}\\, \\mathbb{R} \\to \\mathrm{Vec}\\, \\mathrm{n}\\, \\mathbb{R}'),
            ('(c : ℝ) → Vec c ℝ → Vec c ℝ',
             '\\left(\\mathrm{c} : \\mathbb{R}\\right) \\to \\mathrm{Vec}\\, \\mathrm{c}\\, \\mathbb{R} \\to \\mathrm{Vec}\\, \\mathrm{c}\\, \\mathbb{R}'),
            ('ℝ → {r : ℝ | r ≥ 0}', '\\mathbb{R} \\to \\{\\mathrm{r} : \\mathbb{R} \\mid \\mathrm{r} \\ge 0\\}'),
            ('Vec m {r : Vec n ℝ | min r ≥ 0 ∧ sum r = 1}',
             '\\mathrm{Vec}\\, \\mathrm{m}\\, \\{\\mathrm{r} : \\mathrm{Vec}\\, \\mathrm{n}\\, \\mathbb{R} \\mid \\left(\\mathrm{min}(\\mathrm{r}) \\ge 0\\right) \\land \\left(\\mathrm{sum}(\\mathrm{r}) = 1\\right)\\}'),
        ]
        for source, expected in cases:
            self.assertEqual(Sh.tex_type(Sx.Parser(Sx.tokenize(source)).parse_type()), expected, source)

    def check_leaves(self, e, source):
        self.assertEqual(printed(Sh.tex(e)), leaves(e), source)

    def test_latex_keeps_every_name_and_number_of_the_examples(self):
        count = 0
        for path in sorted(glob.glob(os.path.join(EXAMPLES, '*.ax'))):
            with open(path, encoding='utf-8') as handle:
                text = handle.read()
            for decl in Sx.parse_program(text):
                if isinstance(decl, Sx.Clause):
                    self.check_leaves(decl.body, decl.name)
                    count += 1
                    if decl.guard is not None:
                        self.check_leaves(decl.guard, decl.name)
                        count += 1
        self.assertGreater(count, 40)

    def test_latex_keeps_every_name_and_number_of_random_terms(self):
        rng = random.Random(20261225)
        for _ in range(400):
            for term, names in ((real_term, ['x', 'y']), (int_term, ['n', 'm'])):
                source = term(rng, 4, names)
                self.check_leaves(Sx.parse_expr(source), source)


class Documents(unittest.TestCase):
    def attention(self):
        return sheet(read('attention.ax'), 'examples/attention.ax')

    def test_markdown_has_the_equation_in_both_spellings_and_the_conditions(self):
        text = Sh.markdown([self.attention()])
        self.assertTrue(text.startswith('# Reference\n\nGenerated by `aleth show`'))
        self.assertIn('\n## examples/attention.ax\n\n> Attention(Q, K, V) = softmax(QKᵀ / √d_k) V\n'
                      '> Vaswani et al., "Attention Is All You Need" (2017), equation 1.\n', text)
        self.assertIn('\n### `attend`\n\n$$\n\\mathrm{attend}(\\mathrm{T}, \\mathrm{D}, \\mathrm{q}, \\mathrm{k}, \\mathrm{v}) = ', text)
        self.assertIn('\n```aleth\nattend T D q k v ≔ matmul (msoftmax', text)
        for row in ('- **parameters:** `T : ℤ`, where `T > 0`, `D : ℤ`, where `D > 0`, `q : Vec T (Vec D ℝ)`',
                    '- **dimensions:** `T`, `D`',
                    '- **needs:** `T > 0`, `D > 0`',
                    '- **gives:** `Vec T (Vec D ℝ)`',
                    '- **trusts:** `matmul`, `mscale`, `msoftmax`, `rsqrt`, `toRealPos`, `transpose`'):
            self.assertIn(row, text)
        self.assertTrue(text.endswith('\n`attend`, line 4.\n'))

    def test_markdown_with_the_prelude(self):
        text = Sh.markdown([self.attention()], with_prelude=True)
        self.assertIn('| Primitive | Contract | Needs | Gives |\n|---|---|---|---|\n', text)
        self.assertIn('| `rsqrt` | `{x : ℝ \\| x > 0} → {r : ℝ \\| r > 0}` | `x > 0` | ℝ, where `r > 0` |\n', text)
        self.assertIn('| `softmax` | `(n : ℤ \\| n > 0) → Vec n ℝ → {z : Vec n ℝ \\| min z ≥ 0 ∧ sum z = 1}` | `n > 0` | '
                      'Vec n ℝ, where `min z ≥ 0 ∧ sum z = 1` |\n', text)
        self.assertEqual(text.count('\n| `'), len(K.prelude()))
        self.assertEqual([c['name'] for c in Sh.prelude()], [d.name for d in K.prelude()])
        self.assertEqual(len(Sh.prelude()), 25)

    def test_a_contract_declared_in_the_file_is_marked_as_trusted_not_proved(self):
        text = Sh.markdown([sheet(read('rmsnorm.ax'), 'examples/rmsnorm.ax')])
        self.assertIn('\n```aleth\nprim sum : (n : ℤ) → Vec n {r : ℝ | r ≥ 0} → {r : ℝ | r ≥ 0}\n```\n\n'
                      'A contract declared in this file. The checker trusts it; it is not proved here.', text)
        self.assertIn('- **assumed here:** `sum`\n', text)

    def test_what_is_not_established_is_listed(self):
        text = Sh.markdown([sheet(read('holes.ax'), 'examples/holes.ax')])
        self.assertIn('- **not established:** `?next`', text)
        self.assertIn('- **not established:** `?choice`', text)

    def test_each_comment_is_printed_once(self):
        text = Sh.markdown([sheet(read('sign.ax'), 'examples/sign.ax')])
        self.assertEqual(text.count('one clause per case'), 1)

    def test_latex_is_core_latex(self):
        docs = [sheet(read(os.path.basename(p)), os.path.basename(p)) for p in sorted(glob.glob(os.path.join(EXAMPLES, '*.ax')))]
        text = Sh.latex(docs, with_prelude=True)
        self.assertLessEqual(set(re.findall(r'\\([A-Za-z]+)', text)), CORE_LATEX)
        self.assertNotIn('usepackage', text)
        self.assertTrue(text.startswith('% Written out by `aleth show`.'))
        self.assertIn('\n\\mathrm{rsqrt} : \\{\\mathrm{x} : \\mathbb{R} \\mid \\mathrm{x} > 0\\} \\to ', text)
        self.assertIn('\\begin{align*}\n\\mathrm{attend}(\\mathrm{T}, \\mathrm{D}, \\mathrm{q}, \\mathrm{k}, \\mathrm{v}) &= \\mathrm{matmul}(', text)
        self.assertIn(' \\\\\n\\mathrm{sign}(\\mathrm{n}) &= 0 \\quad \\mathsf{if}\\ \\mathrm{n} = 0 \\\\\n', text)   # a row per clause
        self.assertIn('% sum, line 12\n', text)
        self.assertIn('\\mathrm{sum} &: \\left(\\mathrm{n} : \\mathbb{Z}\\right) \\to ', text)


class ShowCommand(unittest.TestCase):
    def test_json_for_one_file(self):
        status, out = call('show', ATTENTION_PATH)
        self.assertEqual((status, out['state'], out['file'], out['hash']), (0, 'done', ATTENTION_PATH, 'sha256:9346c226d209cbee'))
        self.assertEqual([c['name'] for c in out['definitions']], ['attend'])
        self.assertNotIn('prelude', out)
        status, out = call('show', ATTENTION_PATH, '--prelude')
        self.assertEqual((status, len(out['prelude'])), (0, 25))

    def test_several_files_and_the_worst_state(self):
        holes, numbers = os.path.join(EXAMPLES, 'holes.ax'), os.path.join(EXAMPLES, 'numbers.ax')
        status, out = call('show', ATTENTION_PATH, holes, numbers)
        self.assertEqual((status, out['state'], [d['state'] for d in out['files']]), (2, 'errors', ['done', 'goals', 'errors']))
        self.assertEqual([d['file'] for d in out['files']], [ATTENTION_PATH, holes, numbers])
        status, out = call('show', ATTENTION_PATH, holes)
        self.assertEqual((status, out['state']), (3, 'goals'))

    def test_markdown_written_and_checked(self):
        command = ['show', ATTENTION_PATH, MLP_PATH, '--format', 'md', '--prelude', '--output']
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, 'reference.md')
            status, out = call(*(command + [target]))
            self.assertEqual((status, out['state'], out['current'], out['changed'], out['programs']), (0, 'done', True, True, 'done'))
            with open(target, encoding='utf-8') as handle:
                self.assertIn('### `mlp`', handle.read())
            status, out = call(*(command + [target, '--check']))
            self.assertEqual((status, out['current'], out['changed']), (0, True, False))
            self.assertTrue(os.path.getmtime(target) > 0)                       # `--check` leaves the file alone
            with open(target, 'a', encoding='utf-8') as handle:
                handle.write('edited by hand\n')
            status, out = call(*(command + [target, '--check']))
            self.assertEqual((status, out['state'], out['current']), (2, 'errors', False))
            with open(target, encoding='utf-8') as handle:              # `--check` writes nothing
                self.assertTrue(handle.read().endswith('edited by hand\n'))
            status, out = call(*(command + [target]))
            self.assertEqual((status, out['current'], out['changed']), (0, True, True))
            status, out = call(*(command + [target, '--check']))
            self.assertEqual(status, 0)

    def test_a_document_with_unfinished_programs_in_it_is_still_written(self):
        """The status describes the document.  The states of the programs are in the document."""
        holes, numbers = os.path.join(EXAMPLES, 'holes.ax'), os.path.join(EXAMPLES, 'numbers.ax')
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, 'reference.md')
            status, out = call('show', numbers, holes, ATTENTION_PATH, MLP_PATH, '--format', 'md', '--output', target)
            self.assertEqual((status, out['state'], out['programs']), (0, 'done', 'errors'))
            with open(target, encoding='utf-8') as handle:
                text = handle.read()
            self.assertLess(text.index('## ' + ATTENTION_PATH), text.index('## ' + holes))          # one order,
            self.assertLess(text.index('## ' + holes), text.index('## ' + numbers))                    # whatever the shell's
            self.assertIn('- **not established:** `?next`', text)
            self.assertIn('- **not established:** `E-RESULT`', text)
            status, out = call('show', numbers, holes, ATTENTION_PATH, MLP_PATH, '--format', 'md', '--output', target, '--check')
            self.assertEqual((status, out['current']), (0, True))

    def test_latex_and_markdown_to_stdout(self):
        status, out = call('show', ATTENTION_PATH, '--format', 'latex')
        self.assertEqual((status, out['format']), (0, 'latex'))
        self.assertIn('\\begin{align*}', out['text'])
        status, out = call('show', ATTENTION_PATH, '--format', 'md')
        self.assertEqual((status, out['format'], out['lines'] > 0), (0, 'md', True))

    def test_a_file_that_cannot_be_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'broken.ax')
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write('f : →\n')
            status, out = call('show', path)
            self.assertEqual((status, out['state'], out['definitions']), (2, 'errors', []))


if __name__ == '__main__':
    unittest.main()
