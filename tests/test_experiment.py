"""The experiment harness.

An experiment goes through gates in the order its evidence is produced.  These tests fix each
one: the kernel checks a configuration with its own arithmetic; an experiment that is refused
runs nothing; a run leaves a record that says exactly what was run; a criterion fixed before the
run is read from that record and from nothing else; and whatever a command did, failed, hung or
lied, is written down as it happened.
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from aleth import experiment as X
from aleth import helpers as H
from aleth import kernel as K
from tests.test_cli import EXAMPLES, call

ROOT = os.path.dirname(EXAMPLES)
GRADIENT = os.path.join(EXAMPLES, 'gradient.ax')
SCRIPT = os.path.join(ROOT, 'experiments', 'linear_regression.py')
TASK = os.path.join(ROOT, 'tasks', 'linear-regression.json')
EXPERIMENT = os.path.join(ROOT, 'experiments', 'linear-regression.json')


class Workspace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.runs = os.path.join(self.dir, 'runs')

    def tearDown(self):
        self.tmp.cleanup()

    def experiment(self, **changes):
        """An experiment file for the gradient-descent example, with `changes` applied."""
        config = {'name': 'gradient', 'task': TASK, 'program': GRADIENT, 'function': 'train', 'backend': 'python',
                  'gate': {'constants': {'rate': 0.1}}, 'seeds': [1, 2, 3], 'budget': {'seconds_per_seed': 60},
                  'command': '{python} %s --model {model} --seed {seed} --out {out}' % SCRIPT}
        config.update(changes)
        path = os.path.join(self.dir, 'experiment%d.json' % len(os.listdir(self.dir)))
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(config, handle)
        return path

    def run_it(self, config, **options):
        out = X.experiment(config, self.runs, **options)
        return out, out.get('run')

    @staticmethod
    def read(run, *parts):
        with open(os.path.join(run, *parts), encoding='utf-8') as handle:
            return json.load(handle) if parts[-1].endswith('.json') else handle.read()


class TheGate(unittest.TestCase):
    def test_a_configuration_the_program_allows(self):
        out = X.gate(GRADIENT, {'rate': 0.2})
        self.assertEqual((out['state'], out['constants'], out['diagnostics']), (
            'passes', {'rate': {'was': '0.1', 'now': '0.2'}}, []))
        self.assertIn('\nrate ≔ 0.2\n', out['source'])              # a copy, with the value in it
        self.assertIn('\nrate ≔ 0.1\n', H.read(GRADIENT))           # the program itself is not touched

    def test_one_the_kernel_refuses_with_the_arithmetic_shown(self):
        out = X.gate(GRADIENT, {'rate': 0.3})
        self.assertEqual((out['state'], out['constants']['rate']['now']), ('errors', '0.3'))
        self.assertEqual(out['diagnostics'][0]['code'], 'E-RESULT')
        self.assertEqual(out['diagnostics'][0]['walkthrough'], [{'expr': '0.3·4.0', 'value': 1.2},
                                                                {'expr': '0.3·4.0 < 1.0', 'value': False}])
        self.assertIn('Change the configuration', out['advice'])

    def test_a_condition_that_runs_through_another_constant(self):
        out = X.gate(os.path.join(EXAMPLES, 'hyper.ax'), {'heads': 7})
        self.assertEqual(out['state'], 'errors')
        self.assertEqual(out['constants'], {'heads': {'was': '6', 'now': '7'}})
        self.assertEqual(out['diagnostics'][0]['walkthrough'], [{'expr': 'd_model / heads·heads', 'value': 378},
                                                                {'expr': 'd_model / heads·heads = d_model', 'value': False}])
        self.assertEqual(X.gate(os.path.join(EXAMPLES, 'hyper.ax'), {'heads': 8})['state'], 'passes')

    def test_values_as_the_notation_writes_constants(self):
        self.assertEqual(X.literal(7), '7')
        self.assertEqual(X.literal(True), '⊤')
        self.assertEqual(X.literal(1e-6), '0.000001')
        self.assertEqual(X.literal(100.0), '100.0')
        self.assertEqual(X.literal(-0.5), '-0.5')
        self.assertEqual(X.literal('text'), '"text"')
        for value in (float('inf'), float('nan'), [1], None):
            with self.assertRaises(H.Refused) as caught:
                X.literal(value)
            self.assertEqual(caught.exception.code, 'E-CONFIG')

    def test_what_the_gate_cannot_set(self):
        with self.assertRaises(H.Refused) as caught:
            X.gate(GRADIENT, {'step': 0.5})
        self.assertEqual(caught.exception.code, 'E-CONFIG')
        self.assertIn('does not define a constant `step`', caught.exception.message)
        self.assertIn(GRADIENT, caught.exception.message)              # which program, not just which name

    def test_a_program_that_is_not_done(self):
        out = X.gate(os.path.join(EXAMPLES, 'numbers.ax'), {})
        self.assertEqual((out['state'], out['diagnostics'][0]['code']), ('errors', 'E-RESULT'))
        self.assertEqual(out['message'], 'nothing can be checked against a program whose report does not say `done`.')
        self.assertNotIn('source', out)


class GateCommand(unittest.TestCase):
    def test_exit_status_and_report(self):
        status, out = call('gate', GRADIENT, '--set', 'rate=0.2')
        self.assertEqual((status, out['state'], out['constants']['rate']['now']), (0, 'passes', '0.2'))
        self.assertNotIn('source', out)
        status, out = call('gate', GRADIENT, '--set', 'rate=0.3')
        self.assertEqual((status, out['state']), (2, 'errors'))
        status, out = call('gate', GRADIENT, '--config', EXPERIMENT)
        self.assertEqual((status, out['constants']), (0, {'rate': {'was': '0.1', 'now': '0.1'}}))
        status, out = call('gate', GRADIENT, '--config', EXPERIMENT, '--set', 'rate=0.25')
        self.assertEqual((status, out['constants']['rate']['now']), (2, '0.25'))     # 1.0 < 1.0 is false

    def test_a_setting_must_be_written_name_equals_value(self):
        status, out = call('gate', GRADIENT, '--set', 'rate')
        self.assertEqual((status, out['state'], out['code']), (1, 'refused', 'E-CONFIG'))


class AnExperiment(Workspace):
    def test_one_that_passes_leaves_a_complete_record(self):
        out, run = self.run_it(self.experiment())
        self.assertEqual((out['state'], out['met'], out['needed'], out['void'], out['baseline']), ('pass', 3, 3, None, None))
        self.assertTrue(os.path.isdir(run))
        self.assertEqual(sorted(os.listdir(run)), ['experiment.json', 'model.py', 'program.ax', 'report.md', 'result.json',
                                                   'seed-1', 'seed-2', 'seed-3', 'test.json'])
        for seed in (1, 2, 3):
            self.assertEqual(sorted(os.listdir(os.path.join(run, 'seed-%d' % seed))),
                             ['log.txt', 'manifest.json', 'metrics.jsonl'])
        self.assertIn('\nrate ≔ 0.1\n', self.read(run, 'program.ax'))
        self.assertIn('"""train k n a w x t | k = 0 ≔ w', self.read(run, 'model.py'))     # the model names its equation
        self.assertIn('assert _conforms(x, (n,)), \'`train`: argument `x` must be of type Vec n ℝ\'', self.read(run, 'model.py'))
        self.assertEqual(sorted(out['hashes']), ['config', 'kernel', 'model', 'program', 'script', 'task'])
        self.assertEqual(out['hashes']['kernel'], X.kernel_hashes())
        self.assertEqual(out['hashes']['script'], X.file_hash(SCRIPT))
        record = self.read(run, 'experiment.json')
        self.assertEqual((record['task']['name'], record['commit'] is not None, record['result']), ('linear-regression', True, 'pass'))
        self.assertEqual(record['test'], {'cases': 20, 'state': 'done', 'disagreed': []})
        self.assertEqual(self.read(run, 'result.json')['state'], 'pass')

    def test_each_number_is_the_last_metric_a_seed_wrote(self):
        out, run = self.run_it(self.experiment())
        for seed in out['seeds']:
            lines = [json.loads(line) for line in self.read(run, 'seed-%d' % seed['seed'], 'metrics.jsonl').splitlines()]
            self.assertEqual([line['step'] for line in lines], [1, 2, 3, 4, 5])
            falling = [line['heldout_mse'] for line in lines]
            self.assertTrue(all(a > b for a, b in zip(falling, falling[1:])), falling)       # it learns
            self.assertEqual(seed['metric'], falling[-1])
            self.assertTrue(seed['meets'])
        text = self.read(run, 'report.md')
        for seed in out['seeds']:
            self.assertIn('| %d | ran |' % seed['seed'], text)
            self.assertIn('%g | yes |' % seed['metric'], text)
        self.assertIn('**Result: pass.** 3 of 3 seeds met the criterion (`heldout_mse` at most 1e-06).', text)
        self.assertIn('**Goal.** Fit y = 2x', text)
        self.assertIn('with `rate` set to 0.1.', text)
        self.assertIn('the implementations agreed with the reference on 20 inputs (`test.json`)', text)

    def test_a_criterion_that_is_not_met(self):
        config = self.experiment(command='{python} %s --model {model} --seed {seed} --out {out} --epochs 1' % SCRIPT)
        out, run = self.run_it(config)
        self.assertEqual((out['state'], out['met'], out['needed']), ('fail', 0, 3))
        for seed in out['seeds']:
            self.assertEqual((seed['status'], seed['meets']), ('ran', False))
            self.assertGreater(seed['metric'], 1e-6)
        self.assertEqual(self.read(run, 'result.json')['state'], 'fail')
        self.assertIn('**Result: fail.** 0 of 3 seeds', self.read(run, 'report.md'))
        self.assertEqual(self.read(run, 'experiment.json')['result'], 'fail')

    def test_the_gate_stops_what_the_kernel_refuses_before_anything_runs(self):
        config = self.experiment(gate={'constants': {'rate': 0.3}})
        out = X.experiment(config, self.runs)
        self.assertEqual((out['state'], out['code'], out['gate']['state']), ('refused', 'E-GATE', 'errors'))
        self.assertEqual(out['gate']['diagnostics'][0]['walkthrough'][0]['value'], 1.2)
        self.assertFalse(os.path.exists(self.runs))                                        # no record of a run there was not

    def test_the_task_fixes_the_criterion(self):
        with self.assertRaises(H.Refused) as caught:
            self.run_it(self.experiment(criterion={'metric': 'heldout_mse', 'at_most': 1.0}))
        self.assertEqual(caught.exception.message, 'the criterion is fixed by the task; the experiment cannot set one of its own')
        with self.assertRaises(H.Refused) as caught:
            self.run_it(self.experiment(function='loss'))
        self.assertIn('the experiment runs `loss`', caught.exception.message)
        with self.assertRaises(H.Refused) as caught:
            self.run_it(self.experiment(task=None, criterion={'metric': 'm'}))
        self.assertIn('exactly one of `at_most` and `at_least`', caught.exception.message)

    def test_an_experiment_without_a_task_states_its_own_criterion(self):
        out, run = self.run_it(self.experiment(task=None, criterion={'metric': 'heldout_mse', 'at_most': 1e-6}))
        self.assertEqual((out['state'], out['criterion']), ('pass', {'metric': 'heldout_mse', 'at_most': 1e-6}))
        self.assertEqual(self.read(run, 'experiment.json')['task'], None)
        self.assertNotIn('task', self.read(run, 'experiment.json')['hashes'])
        out, run = self.run_it(self.experiment(task=None, criterion={'metric': 'heldout_mse', 'at_least': 1e-6}))
        self.assertEqual(out['state'], 'fail')

    def test_without_a_criterion_a_run_passes_when_it_completes_and_logs(self):
        out, _ = self.run_it(self.experiment(task=None))
        self.assertEqual((out['state'], out['criterion'], out['seeds'][0]['metric']), ('pass', None, None))
        self.assertTrue(all(s['meets'] for s in out['seeds']))

    def test_a_dry_run_passes_the_gates_and_runs_nothing(self):
        out, run = self.run_it(self.experiment(), dry_run=True)
        self.assertEqual((out['state'], out['gates'], out['seeds']), ('ready', ['check', 'gate', 'test'], [1, 2, 3]))
        self.assertEqual(len(out['commands']), 3)
        self.assertIn('%s --model %s --seed 2 --out %s' % (SCRIPT, os.path.join(run, 'model.py'), os.path.join(run, 'seed-2')),
                      out['commands'][1])
        self.assertTrue(out['commands'][0].startswith(sys.executable))
        self.assertEqual(sorted(os.listdir(run)), ['experiment.json', 'model.py', 'program.ax', 'test.json'])

    def test_the_archive_is_never_rewritten(self):
        _, first = self.run_it(self.experiment())
        before = {name: self.read(first, name) for name in ('result.json', 'report.md')}
        stamp = os.path.getmtime(os.path.join(first, 'result.json'))
        _, second = self.run_it(self.experiment())
        self.assertNotEqual(first, second)
        self.assertEqual(before, {name: self.read(first, name) for name in before})
        self.assertEqual(os.path.getmtime(os.path.join(first, 'result.json')), stamp)
        self.assertEqual(len(os.listdir(self.runs)), 2)

    def test_against_a_baseline(self):
        weak = self.experiment(command='{python} %s --model {model} --seed {seed} --out {out} --epochs 1' % SCRIPT)
        _, baseline = self.run_it(weak)
        out, run = self.run_it(self.experiment(baseline=baseline))
        self.assertEqual(out['baseline']['run'], baseline)
        self.assertEqual((out['baseline']['better'], len(out['baseline']['seeds']), out['baseline']['worse']), (3, 3, 0))
        self.assertIn('**Against the baseline `%s`.** Better on 3 of 3 seeds the two share, worse on 0.' % baseline,
                      self.read(run, 'report.md'))
        # measured the other way round, the weak run is worse on every shared seed
        out, run = self.run_it(self.experiment(command='{python} %s --model {model} --seed {seed} --out {out} --epochs 1' % SCRIPT,
                                               baseline=baseline))
        self.assertEqual((out['baseline']['better'], out['baseline']['worse']), (0, 0))       # the same run: equal, not better

    def test_a_kernel_file_changed_while_the_run_was_on(self):
        real = X.kernel_hashes
        calls = []
        def changing():
            calls.append(1)
            return real() if len(calls) == 1 else dict(real(), **{'solve.py': 'sha256:something else'})
        with mock.patch.object(X, 'kernel_hashes', changing):
            out, run = self.run_it(self.experiment())
        self.assertEqual((out['state'], out['void']), ('void', 'a kernel file changed while the experiment ran, so what '
                                                       'was checked is not what is checked now'))
        result = self.read(run, 'result.json')
        self.assertEqual((result['state'], result['met'], result['void']), ('void', 3, out['void']))
        self.assertIn('**Void.** a kernel file changed', self.read(run, 'report.md'))


class WhatACommandDid(Workspace):
    def command(self, text, **more):
        return self.experiment(task=None, command=text, **more)

    def test_one_that_fails(self):
        out, run = self.run_it(self.command('{python} -c "import sys; raise SystemExit(3)"'))
        self.assertEqual(out['state'], 'fail')
        manifest = self.read(run, 'seed-1', 'manifest.json')
        self.assertEqual((manifest['status'], manifest['exit_code'], manifest['metrics'], manifest['final']), ('failed', 3, [], None))
        self.assertEqual(self.read(run, 'seed-1', 'log.txt'), '')
        self.assertIn('| 1 | failed |', self.read(run, 'report.md'))

    def test_one_that_prints_an_error(self):
        out, run = self.run_it(self.command('{python} -c "import sys; print(\'bad weight\'); sys.exit(1)"'))
        self.assertEqual(self.read(run, 'seed-1', 'log.txt'), 'bad weight\n')              # what it printed is kept
        self.assertEqual(out['seeds'][0]['status'], 'failed')

    def test_one_that_writes_nothing(self):
        out, run = self.run_it(self.command('{python} -c "pass"'))
        self.assertEqual((out['state'], out['seeds'][0]['status']), ('fail', 'no metrics'))

    def test_one_that_writes_something_that_is_not_metrics(self):
        command = '{python} -c "import sys; open(sys.argv[1], \'w\').write(\'loss: good\\n\')" {out}/metrics.jsonl'
        out, run = self.run_it(self.command(command))
        manifest = self.read(run, 'seed-1', 'manifest.json')
        self.assertEqual((manifest['status'], manifest['error']), ('failed', 'line 1 of metrics.jsonl is not JSON'))

    def test_one_that_runs_out_of_time(self):
        out, run = self.run_it(self.command('{python} -c "import time; time.sleep(20)"', budget={'seconds_per_seed': 0.5}))
        manifest = self.read(run, 'seed-1', 'manifest.json')
        self.assertEqual((manifest['status'], manifest['exit_code'], manifest['error']), ('timeout', None, 'longer than 0.5 seconds'))
        self.assertLess(manifest['seconds'], 5)
        self.assertEqual(out['state'], 'fail')

    def test_one_that_is_not_there(self):
        out, run = self.run_it(self.command('{python} no_such_script.py'))
        self.assertEqual((out['seeds'][0]['status'], self.read(run, 'seed-1', 'manifest.json')['exit_code']), ('failed', 2))

    def test_a_placeholder_that_cannot_be_filled_is_refused_before_any_record(self):
        with self.assertRaises(H.Refused) as caught:
            self.run_it(self.command('{python} %s --seed {sd}' % SCRIPT))
        self.assertEqual(caught.exception.code, 'E-CONFIG')
        self.assertIn('{python}, {model}, {program}, {seed}, {out}, {run}, {config}', caught.exception.message)
        self.assertFalse(os.path.isdir(self.runs))

    def test_a_path_with_a_space_in_it_stays_one_argument(self):
        self.runs = os.path.join(self.dir, 'run dir')
        out, run = self.run_it(self.experiment())
        self.assertEqual((out['state'], [s['status'] for s in out['seeds']]), ('pass', ['ran'] * 3))
        self.assertTrue(self.read(run, 'seed-1', 'manifest.json')['out'].startswith(os.path.join(self.runs, '')))

    def test_the_command_is_split_before_the_paths_go_in(self):
        argv = X.argv('{python} tool.py --name {config} --seed {seed}',
                      {'python': '/usr/bin/python3', 'config': "/a b/task's.json", 'seed': '1'})
        self.assertEqual(argv, ['/usr/bin/python3', 'tool.py', '--name', "/a b/task's.json", '--seed', '1'])


class WhatAnExperimentMustSay(Workspace):
    def refused(self, **changes):
        with self.assertRaises(H.Refused) as caught:
            self.run_it(self.experiment(**changes))
        self.assertEqual(caught.exception.code, 'E-CONFIG')
        return caught.exception.message

    def test_each_missing_or_mistaken_piece_is_named(self):
        self.assertIn('must name `command`', self.refused(command=''))
        self.assertIn('`seeds` is a list of integers', self.refused(seeds=[]))
        self.assertIn('`seeds` repeats a seed', self.refused(seeds=[1, 1]))
        self.assertIn('`backend` is `python` or `torch`', self.refused(backend='jax'))
        self.assertIn('whose `constants` map names to values', self.refused(gate={'constants': [1]}))
        self.assertIn('`seconds_per_seed` is a number above zero', self.refused(budget={'seconds_per_seed': 0}))
        self.assertIn('letters, digits, `-` and `_` only', self.refused(name='a/b'))
        self.assertIn('`baseline` is the directory of an earlier run', self.refused(baseline=7))
        self.assertIn('`gate` is an object', self.refused(gate=[]))

    def test_a_file_that_is_not_an_experiment(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'bad.json')
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write('[1, 2]')
            with self.assertRaises(H.Refused) as caught:
                X.experiment(path, self.runs)
            self.assertIn('must be a JSON object', caught.exception.message)
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write('{')
            with self.assertRaises(H.Refused) as caught:
                X.experiment(path, self.runs)
            self.assertIn('is not JSON', caught.exception.message)

    def test_a_criterion_that_asks_for_more_seeds_than_there_are(self):
        with self.assertRaises(H.Refused) as caught:
            X.result_of({'metric': 'm', 'at_most': 1.0, 'seeds': 5}, [{'seed': 1, 'status': 'ran', 'seconds': 0.1, 'metrics': []}])
        self.assertIn('asks for 5 seeds', caught.exception.message)

    def test_a_task_that_asks_for_more_seeds_than_the_experiment_has_stops_it_before_any_record(self):
        task = os.path.join(self.dir, 'task.json')
        with open(task, 'w', encoding='utf-8') as handle:
            json.dump({'name': 'five seeds', 'program': GRADIENT, 'function': 'train',
                       'criterion': {'metric': 'heldout_mse', 'at_most': 1e-6, 'seeds': 5}}, handle)
        with self.assertRaises(H.Refused) as caught:
            self.run_it(self.experiment(task=task))
        self.assertEqual(caught.exception.code, 'E-CONFIG')
        self.assertIn('asks for 5 seeds and the experiment has 3', caught.exception.message)
        self.assertFalse(os.path.isdir(self.runs))

    def test_a_program_the_backend_cannot_translate_is_refused_before_any_record(self):
        program = os.path.join(self.dir, 'contract.ax')
        with open(program, 'w', encoding='utf-8') as handle:
            handle.write('prim mystery : ℝ → ℝ\nf : ℝ → ℝ\nf x ≔ mystery x\n')
        with self.assertRaises(H.Refused) as caught:
            self.run_it(self.experiment(program=program, function='f', task=None, gate={'constants': {}}))
        self.assertEqual(caught.exception.code, 'E-EMIT')
        self.assertIn('`mystery` is only a contract declared in this file', caught.exception.message)
        self.assertFalse(os.path.isdir(self.runs))


class TheSmokeTestCanStopAnExperiment(Workspace):
    def test_an_implementation_that_disagrees(self):
        broken = {'state': 'errors', 'cases': 20, 'candidates': {'python': {'status': 'disagree'}, 'torch': {'status': 'skipped'}}}
        with mock.patch.object(X.T, 'test', return_value=broken):
            out, run = self.run_it(self.experiment())
        self.assertEqual((out['state'], out['code'], out['test']['disagreed']), ('refused', 'E-TEST', ['python']))
        self.assertEqual(sorted(os.listdir(run)), ['experiment.json', 'program.ax', 'test.json'])   # no model, no seed
        self.assertIn('disagreed with the reference', self.read(run, 'experiment.json')['refused'])

    def test_a_test_that_cannot_be_run_marks_the_record_too(self):
        with mock.patch.object(X.T, 'test', side_effect=H.Refused('E-SAMPLE', 'no admissible input was found for `train`')):
            with self.assertRaises(H.Refused) as caught:
                self.run_it(self.experiment())
        self.assertEqual(caught.exception.code, 'E-SAMPLE')
        [run] = [os.path.join(self.runs, d) for d in os.listdir(self.runs)]
        self.assertEqual(sorted(os.listdir(run)), ['experiment.json', 'program.ax'])   # no model, no seed
        self.assertIn('no admissible input was found', self.read(run, 'experiment.json')['refused'])


class ExperimentCommand(Workspace):
    def test_exit_status(self):
        config = self.experiment()
        status, out = call('experiment', config, '--runs', self.runs)
        self.assertEqual((status, out['state']), (0, 'pass'))
        status, out = call('experiment', self.experiment(gate={'constants': {'rate': 0.3}}), '--runs', self.runs)
        self.assertEqual((status, out['state'], out['code']), (1, 'refused', 'E-GATE'))
        status, out = call('experiment', self.experiment(criterion={'metric': 'heldout_mse', 'at_most': 1e-6}),
                           '--runs', self.runs)                                      # the task forbids it
        self.assertEqual((status, out['code']), (1, 'E-CONFIG'))
        status, out = call('experiment', config, '--runs', self.runs, '--dry-run')
        self.assertEqual((status, out['state']), (0, 'ready'))

    def test_the_example_in_the_repository(self):
        status, out = call('experiment', EXPERIMENT, '--runs', self.runs)
        self.assertEqual((status, out['state'], out['met'], out['needed'], out['name']), (0, 'pass', 3, 3, 'linear-regression'))

    def test_the_pytorch_backend_passes_the_gates(self):
        """The torch model is written and recorded; the command here only reads it."""
        # Braces that are not placeholders are doubled, as in any Python format string, and the
        # inner double quotes are escaped, as the shell that reads the command needs them to be.
        command = '{python} -c "import sys; open(sys.argv[1], \'w\').write(\'{{\\"step\\": 1, \\"m\\": 2.0}}\\n\')" {out}/metrics.jsonl'
        config = self.experiment(task=None, program=os.path.join(EXAMPLES, 'mlp.ax'), function='mlp', backend='torch',
                                 gate={}, command=command, criterion={'metric': 'm', 'at_least': 1.0})
        out, run = self.run_it(config)
        self.assertEqual(out['state'], 'pass')
        model = self.read(run, 'model.py')
        self.assertIn('import torch', model)
        self.assertIn('def mlp(D, H, C, w1, b1, w2, b2, x):', model)
        self.assertIn('assert _conforms(w1, (H, D))', model)
        self.assertNotIn('heldout_mse', model)

    def test_the_pytorch_training_template_is_at_least_valid_python(self):
        path = os.path.join(ROOT, 'experiments', 'torch_train.py')
        with open(path, encoding='utf-8') as handle:
            source = handle.read()
        compile(source, path, 'exec')
        tree = ast.parse(source)
        flags = {a.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
                 for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
        self.assertLessEqual({'--model', '--function', '--data', '--seed', '--out', '--steps', '--rate'}, flags)
        self.assertIn("open(os.path.join(args.out, 'metrics.jsonl')", source)      # where the harness reads metrics from


if __name__ == '__main__':
    unittest.main()
