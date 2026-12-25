"""End-to-end tests: the protocol an agent uses, driven the way an agent would drive it."""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest

from aleth import cli, helpers as H

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples')


def call(*argv):
    """Run one command; return (exit status, the JSON document it printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        status = cli.main([str(a) for a in argv])
    return status, json.loads(out.getvalue())


class Workspace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def copy(self, name: str) -> str:
        target = os.path.join(self.dir, name)
        shutil.copy(os.path.join(EXAMPLES, name), target)
        return target

    @staticmethod
    def codes(report):
        return [d['code'] for d in report['diagnostics']]


class Checking(Workspace):
    def test_examples_that_should_be_done(self):
        for name in ('sign.ax', 'clamp.ax', 'fact.ax', 'halve.ax', 'ack.ax'):
            status, report = call('check', self.copy(name))
            self.assertEqual((status, report['state'], report['diagnostics']), (0, 'done', []), name)
            self.assertTrue(report['hash'].startswith('sha256:'))

    def test_examples_that_should_have_goals(self):
        status, report = call('check', self.copy('holes.ax'))
        self.assertEqual((status, report['state']), (3, 'goals'))
        self.assertEqual([g['id'] for g in report['goals']], ['next', 'choice', 'mark'])

    def test_a_missing_condition_comes_with_a_counterexample_and_repairs(self):
        status, report = call('check', self.copy('ratio.ax'))
        self.assertEqual((status, report['state']), (2, 'errors'))
        d = report['diagnostics'][0]
        self.assertEqual((d['code'], d['symbol'], d['needed'], d['counterexample']), ('E-COND', 'ratio', 'b ≠ 0', {'a': 0, 'b': 0}))
        self.assertEqual([r['id'] for r in d['repairs']], ['r2', 'r1'])
        self.assertEqual(d['repairs'][0]['new_hole'], 'h_1')

    def test_uncovered_inputs(self):
        status, report = call('check', self.copy('bucket.ax'))
        d = report['diagnostics'][0]
        self.assertEqual(d['code'], 'E-COVER')
        self.assertTrue(0 <= d['counterexample']['n'] <= 100)

    def test_a_boolean_condition_is_refuted_with_an_input(self):
        status, report = call('check', self.copy('logic.ax'))
        self.assertEqual(self.codes(report), ['E-RESULT'])
        # any input with p = ⊥ satisfies "p → q" and breaks the claim
        self.assertFalse(report['diagnostics'][0]['counterexample']['p'])

    def test_the_loop_memory_names_an_unchanged_file(self):
        path = self.copy('bucket.ax')
        _, first = call('check', path)
        _, second = call('check', path)
        _, third = call('check', path)
        self.assertEqual((first['attempts'], first['unchanged']), (1, False))
        self.assertEqual((second['attempts'], second['unchanged']), (2, True))
        self.assertEqual(third['attempts'], 3)
        self.assertEqual(self.codes(second), ['E-COVER', 'I-UNCHANGED'])
        with open(path, 'a', encoding='utf-8') as handle:
            handle.write('\n')
        _, changed = call('check', path)
        self.assertEqual((changed['attempts'], changed['unchanged']), (1, False))
        _, quiet = call('check', path, '--no-memory')
        self.assertEqual((quiet['attempts'], quiet['unchanged']), (1, False))

    def test_a_finished_file_is_not_nagged(self):
        path = self.copy('sign.ax')
        call('check', path)
        _, again = call('check', path)
        self.assertEqual((again['state'], again['unchanged']), ('done', False))

    def test_unreadable_programs(self):
        path = os.path.join(self.dir, 'broken.ax')
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write('f : ℤ → ℤ\nf n ≔ n +\n')
        status, report = call('check', path)
        self.assertEqual((status, report['state'], self.codes(report)), (2, 'errors', ['E-PARSE']))
        status, report = call('check', os.path.join(self.dir, 'missing.ax'))
        self.assertEqual((status, report['state'], report['code']), (1, 'refused', 'E-FILE'))


class RepairingAndFilling(Workspace):
    def test_from_missing_condition_to_done(self):
        path = self.copy('ratio.ax')
        status, report = call('check', path)
        d = report['diagnostics'][0]
        at = '%d:%d' % (d['at']['line'], d['at']['col'])

        status, after = call('repair', path, '--code', 'E-COND', '--at', at, '--with', 'r2', '--expect-hash', report['hash'])
        self.assertEqual((status, after['state'], after['applied']), (3, 'goals', True))
        self.assertEqual(after['goals'][0]['id'], 'h_1')
        self.assertEqual(after['goals'][0]['hypotheses'], ['¬(b ≠ 0)'])
        with open(path, encoding='utf-8') as handle:
            self.assertIn('ratio a b ≔ if b ≠ 0 then div a b else ?h_1', handle.read())

        status, goal = call('goal', path, '--hole', 'h_1', '--expect-hash', after['hash'])
        self.assertEqual((status, goal['type'], [l['name'] for l in goal['locals']]), (3, 'ℤ', ['a', 'b']))

        # a stale hash is refused and the file is left alone
        status, stale = call('fill', path, '--hole', 'h_1', '--with', '0', '--expect-hash', report['hash'])
        self.assertEqual((status, stale['state'], stale['code']), (1, 'refused', 'E-ANCHOR'))

        # a value the kernel rejects never reaches the file
        status, bad = call('fill', path, '--hole', 'h_1', '--with', '⊤', '--expect-hash', after['hash'])
        self.assertEqual((status, bad['applied'], bad['written']), (1, False, False))
        self.assertEqual([d['code'] for d in bad['diagnostics']], ['E-TYPE'])
        status, bad = call('fill', path, '--hole', 'h_1', '--with', '?h_1', '--expect-hash', after['hash'])
        self.assertEqual(bad['diagnostics'][0]['code'], 'E-HOLE')

        # a dry run reports without writing
        status, dry = call('fill', path, '--hole', 'h_1', '--with', '0', '--expect-hash', after['hash'], '--dry-run')
        self.assertEqual((status, dry['applied'], dry['written'], dry['state']), (0, True, False, 'done'))
        self.assertEqual(dry['hash'], after['hash'])                      # the file on disk is still the one that was read
        self.assertNotEqual(dry['result_hash'], dry['hash'])
        self.assertEqual(call('check', path)[1]['state'], 'goals')

        status, done = call('fill', path, '--hole', 'h_1', '--with', '0', '--expect-hash', after['hash'])
        self.assertEqual((status, done['state'], done['written']), (0, 'done', True))
        status, ran = call('run', path, 'ratio', '6', '3')
        self.assertEqual((status, ran['result'], ran['type']), (0, 2, 'ℤ'))
        self.assertEqual(call('run', path, 'ratio', '7', '0')[1]['result'], 0)
        self.assertEqual(call('run', path, 'div', '1', '0')[1]['code'], 'E-PRE')

    def test_catch_all_clause(self):
        path = self.copy('bucket.ax')
        _, report = call('check', path)
        d = report['diagnostics'][0]
        at = '%d:%d' % (d['at']['line'], d['at']['col'])
        status, after = call('repair', path, '--code', 'E-COVER', '--at', at, '--with', 'r1', '--expect-hash', report['hash'])
        self.assertEqual((status, after['state']), (3, 'goals'))
        self.assertEqual(after['goals'][0]['hypotheses'], ['¬(n < 0) ∧ ¬(n > 100)'])   # the new clause says which inputs reach it
        with open(path, encoding='utf-8') as handle:
            self.assertEqual(handle.read().splitlines()[-1], 'bucket n | ¬(n < 0) ∧ ¬(n > 100) ≔ ?h_1')
        _, done = call('fill', path, '--hole', 'h_1', '--with', '"in between"', '--expect-hash', after['hash'])
        self.assertEqual((done['state'], done['written']), ('done', True))
        with open(path, encoding='utf-8') as handle:
            self.assertEqual(handle.read().splitlines()[-1], 'bucket n | ¬(n < 0) ∧ ¬(n > 100) ≔ "in between"')
        self.assertEqual(call('run', path, 'bucket', '50')[1]['result'], 'in between')

    def test_calc_finds_values_the_kernel_can_prove(self):
        path = self.copy('holes.ax')
        _, report = call('check', path)
        status, found = call('calc', path, '--hole', 'next', '--expect-hash', report['hash'])
        self.assertEqual((status, found['candidate'], found['written']), (3, 'n + 1', False))   # not written, so holes remain
        self.assertEqual(found['tried'][0], 'n + 1')
        status, applied = call('calc', path, '--hole', 'next', '--expect-hash', report['hash'], '--apply')
        self.assertEqual((applied['candidate'], applied['state']), ('n + 1', 'goals'))
        self.assertEqual([g['id'] for g in applied['goals']], ['choice', 'mark'])
        _, second = call('calc', path, '--hole', 'choice', '--expect-hash', applied['hash'])
        self.assertEqual(second['candidate'], 'a')
        _, third = call('calc', path, '--hole', 'mark', '--expect-hash', second['hash'])
        self.assertEqual(third['candidate'], '⊤')

    def test_calc_reports_when_it_cannot(self):
        path = os.path.join(self.dir, 'open.ax')
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write('f : (n : ℤ) → {z : ℤ | 2·z = n}\nf n ≔ ?x\n')
        _, report = call('check', path)
        status, none = call('calc', path, '--hole', 'x', '--expect-hash', report['hash'])
        self.assertEqual((status, none['state'], none['tried']), (1, 'no-candidate', ['n', '0', '1', '−1']))
        self.assertIn('aleth fill', none['message'])

    def test_repairs_that_do_not_apply(self):
        path = self.copy('ratio.ax')
        _, report = call('check', path)
        d = report['diagnostics'][0]
        at = '%d:%d' % (d['at']['line'], d['at']['col'])
        self.assertEqual(call('repair', path, '--code', 'E-COND', '--at', '9:9', '--with', 'r2', '--expect-hash', report['hash'])[1]['code'], 'E-REPAIR')
        self.assertEqual(call('repair', path, '--code', 'E-COND', '--at', at, '--with', 'r9', '--expect-hash', report['hash'])[1]['code'], 'E-REPAIR')
        self.assertEqual(call('repair', path, '--code', 'E-COND', '--at', at, '--with', 'r1', '--expect-hash', report['hash'])[1]['code'], 'E-REPAIR')
        self.assertEqual(call('repair', path, '--code', 'E-COND', '--at', 'x', '--with', 'r2', '--expect-hash', report['hash'])[1]['code'], 'E-REPAIR')

    def test_negative_values_need_an_equals_sign_on_the_command_line(self):
        path = os.path.join(self.dir, 'neg.ax')
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write('f : ℤ → ℤ\nf n ≔ ?v\n')
        _, report = call('check', path)
        status, done = call('fill', path, '--hole', 'v', '--with=-1', '--expect-hash', report['hash'])
        self.assertEqual((status, done['state']), (0, 'done'))
        self.assertEqual(call('run', path, 'f', '5')[1]['result'], -1)


class RunningAndFormatting(Workspace):
    def test_run_refuses_programs_that_are_not_proved(self):
        path = self.copy('bucket.ax')
        self.assertEqual(call('run', path, 'bucket', '5')[1]['state'], 'refused')
        path = self.copy('holes.ax')
        self.assertEqual(call('run', path, 'succ', '1')[1]['state'], 'refused')

    def test_run_examples(self):
        path = self.copy('fact.ax')
        self.assertEqual(call('run', path, 'fact', '10')[1]['result'], 3628800)
        self.assertEqual(call('run', path, 'fact', '−1')[1]['code'], 'E-PRE')
        self.assertEqual(call('run', path, 'down', '1500')[1]['result'], 0)
        self.assertEqual(call('run', path, 'fact', '1', '2')[1]['code'], 'E-ARITY')
        path = self.copy('ack.ax')
        self.assertEqual(call('run', path, 'ack', '2', '3')[1]['result'], 9)
        path = self.copy('sign.ax')
        self.assertEqual(call('run', path, 'sign', '−7')[1]['result'], -1)
        self.assertEqual(call('run', path, 'nope', '1')[1]['code'], 'E-RUN')
        path = self.copy('halve.ax')
        self.assertEqual(call('run', path, 'third', '10')[1]['result'], 3)

    def test_fmt_rewrites_aliases_into_the_canonical_symbols(self):
        path = os.path.join(self.dir, 'alias.ax')
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write('f : int -> {z : int | z >= 0}   -- ascii\nf n | n <= 0 := 0 - n\nf n := n\n')
        status, report = call('fmt', path, '--check')
        self.assertEqual((status, report['canonical']), (2, False))
        status, report = call('fmt', path)
        self.assertEqual((status, report['changed']), (0, True))
        with open(path, encoding='utf-8') as handle:
            self.assertEqual(handle.read(), 'f : ℤ → {z : ℤ | z ≥ 0}   -- ascii\nf n | n ≤ 0 ≔ 0 − n\nf n ≔ n\n')
        status, again = call('fmt', path, '--check')
        self.assertEqual((status, again['canonical']), (0, True))

    def test_arguments_are_parsed(self):
        self.assertEqual(H.parse_argument('⊤'), True)
        self.assertEqual(H.parse_argument('false'), False)
        self.assertEqual(H.parse_argument('−12'), -12)
        self.assertEqual(H.parse_argument('"a b"'), 'a b')


if __name__ == '__main__':
    unittest.main()
