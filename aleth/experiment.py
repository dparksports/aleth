"""The experiment harness: a configuration against the program's conditions, then runs on record.

Not part of the kernel.  Nothing here decides whether a program is right.  The harness puts the
same rule around experiments that the checker puts around programs: gates decide, an agent
proposes.  In the order the evidence is produced:

  check   the program is `done`                                          (the kernel)
  gate    the configuration's constants satisfy the conditions the
          program states, each substituted into a copy and checked       (the kernel, again)
  test    the implementations compute the checked equations              (`aleth test`)
  run     each seed is run by a command, under a budget, and recorded     (this module)
  result  the records are read against a criterion fixed before the run  (this module)

A run record is a directory that is written once and never rewritten: the program as it was
run, the code generated from it, the configuration, the task, a manifest for every seed, the
result, and a report in which every number names the file it is read from.  An agent can propose
a configuration, a command or a claim.  It cannot change what was recorded, and it cannot grade
its own work: the criterion is read from the task before anything runs.
"""
import datetime
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from aleth import VERSION
from aleth import difftest as T
from aleth import emit as Em
from aleth import helpers as H
from aleth import kernel as K
from aleth import show as Sh
from aleth import syntax as Sx

KERNEL_FILES = ('solve.py', 'kernel.py', 'syntax.py')   # named in every record; a change while a run is on voids it
PLACEHOLDERS = ('python', 'model', 'program', 'seed', 'out', 'run', 'config')
SMOKE_CASES, SMOKE_SECONDS = 20, 30.0


# ------------------------------------------------------------------ files on record


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def file_hash(path: str) -> str:
    with open(path, 'rb') as handle:
        return 'sha256:' + hashlib.sha256(handle.read()).hexdigest()


def kernel_hashes() -> Dict[str, str]:
    """The three kernel files, by content.  Two runs are comparable only if these are equal."""
    folder = os.path.dirname(K.__file__)
    return {name: file_hash(os.path.join(folder, name)) for name in KERNEL_FILES}


def git_commit() -> Optional[str]:
    try:
        done = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def write_json(path: str, doc: dict) -> None:
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(doc, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write('\n')


def load_json(path: str, what: str) -> dict:
    try:
        doc = json.loads(H.read(path))
    except ValueError as err:
        raise H.Refused('E-CONFIG', '%s `%s` is not JSON: %s' % (what, path, err))
    if not isinstance(doc, dict):
        raise H.Refused('E-CONFIG', '%s `%s` must be a JSON object' % (what, path))
    return doc


# ------------------------------------------------------------------ the gate


def literal(value: object) -> str:
    """A configuration value as the notation writes a constant."""
    if isinstance(value, bool):
        return '⊤' if value else '⊥'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise H.Refused('E-CONFIG', 'a real constant must be finite; %r is not' % value)
        text = repr(value)
        if 'e' in text or 'E' in text:
            text = format(Decimal(text), 'f')
        return text if '.' in text else text + '.0'
    if isinstance(value, str):
        return json.dumps(value)
    raise H.Refused('E-CONFIG', 'a constant is a number, a Boolean or text, not %r' % (value,))


def substitute(src: str, report: K.Report, constants: Dict[str, object], path: str) -> Tuple[str, Dict[str, dict]]:
    """The program with each named constant replaced by the given value, as text.  Nothing is
    written to the program file: the result is what the kernel then checks."""
    decls = Sh.file_decls(report)
    edits = []
    for name, value in constants.items():
        clauses = [d for d in decls if isinstance(d, Sx.Clause) and d.name == name]
        if name not in report.consts:
            raise H.Refused('E-CONFIG', '`%s` does not define a constant `%s`. The gate sets constants: the values a '
                                          'program fixes with `name ≔ value`.' % (path, name))
        if len(clauses) != 1:
            raise H.Refused('E-CONFIG', 'in `%s`, `%s` has %d defining clauses; set it in the program' % (path, name, len(clauses)))
        span = clauses[0].body.span
        edits.append((span.start, span.end, literal(value), name, Sx.show(clauses[0].body)))
    candidate, changes = src, {}
    for start, end, text, name, was in sorted(edits, reverse=True):     # from the end, so the offsets stay true
        candidate = candidate[:start] + text + candidate[end:]
        changes[name] = {'was': was, 'now': text}
    return candidate, changes


def gate(path: str, constants: Dict[str, object]) -> dict:
    """Check a configuration against the conditions the program states, without editing it."""
    src = H.read(path)
    report = K.check_source(src)
    out: dict = {'file': path, 'hash': H.digest(src)}
    if report.state != 'done':
        out.update(report.to_dict(path, H.digest(src)))
        out['message'] = 'nothing can be checked against a program whose report does not say `done`.'
        return out
    candidate, changes = substitute(src, report, constants, path)
    checked = K.check_source(candidate)
    out.update(checked.to_dict(path, H.digest(candidate)))
    out['constants'] = changes
    out['source'] = candidate
    out['state'] = 'passes' if checked.state == 'done' else checked.state
    out['advice'] = ('The configuration satisfies every condition the program states.' if checked.state == 'done' else
                     'The kernel refuses this configuration. Each diagnostic names a condition and shows the arithmetic. '
                     'Change the configuration, unless the condition itself is what is wrong.')
    return out


# ------------------------------------------------------------------ what an experiment must say


def criterion_of(spec: object, where: str) -> dict:
    """A criterion as it must be written: one metric, one bound, and how many seeds must meet it."""
    if not isinstance(spec, dict) or not isinstance(spec.get('metric'), str) or not spec['metric'] \
            or ('at_most' in spec) == ('at_least' in spec):
        raise H.Refused('E-CONFIG', '%s: a criterion names a `metric` and has exactly one of `at_most` and `at_least`' % where)
    for key in ('at_most', 'at_least'):
        if key in spec and (not isinstance(spec[key], (int, float)) or isinstance(spec[key], bool)):
            raise H.Refused('E-CONFIG', '%s: `%s` must be a number' % (where, key))
    if 'seeds' in spec and (not isinstance(spec['seeds'], int) or isinstance(spec['seeds'], bool) or spec['seeds'] < 1):
        raise H.Refused('E-CONFIG', '%s: `seeds` is how many seeds must meet the bound, at least 1' % where)
    return dict(spec)


def validate(config: dict, where: str) -> None:
    """Refuse an experiment file that does not say what the harness needs, and say what is missing."""
    for key in ('program', 'function', 'command'):
        if not isinstance(config.get(key), str) or not config[key]:
            raise H.Refused('E-CONFIG', '%s must name `%s`' % (where, key))
    seeds = config.get('seeds')
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise H.Refused('E-CONFIG', '%s: `seeds` is a list of integers, at least one' % where)
    if len(set(seeds)) != len(seeds):
        raise H.Refused('E-CONFIG', '%s: `seeds` repeats a seed' % where)
    if config.get('backend', 'python') not in Em.LANGS:
        raise H.Refused('E-CONFIG', '%s: `backend` is %s' % (where, ' or '.join('`%s`' % b for b in Em.LANGS)))
    gated = config.get('gate', {})
    if not isinstance(gated, dict) or not isinstance(gated.get('constants', {}), dict):
        raise H.Refused('E-CONFIG', '%s: `gate` is an object whose `constants` map names to values' % where)
    budget = config.get('budget', {})
    seconds = budget.get('seconds_per_seed', 120) if isinstance(budget, dict) else None
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds <= 0:
        raise H.Refused('E-CONFIG', '%s: `budget` is an object whose `seconds_per_seed` is a number above zero' % where)
    name = config.get('name', '')
    if not isinstance(name, str) or (name and not all(c.isalnum() or c in '-_' for c in name)):
        raise H.Refused('E-CONFIG', '%s: `name` becomes a directory, so it may hold letters, digits, `-` and `_` only' % where)
    if 'baseline' in config and not isinstance(config['baseline'], str):
        raise H.Refused('E-CONFIG', '%s: `baseline` is the directory of an earlier run' % where)


# ------------------------------------------------------------------ runs on record


def new_run_dir(runs: str, name: str) -> str:
    """A directory no run has used.  The archive is never rewritten, so one is never reused."""
    os.makedirs(runs, exist_ok=True)
    base = os.path.join(runs, '%s-%s' % (time.strftime('%Y%m%dT%H%M%S', time.gmtime()), name))
    path, k = base, 0
    while os.path.exists(path):
        k += 1
        if k > 99:
            raise H.Refused('E-RUN', 'too many runs named `%s` in `%s`' % (name, runs))
        path = '%s-%d' % (base, k)
    os.makedirs(path)
    return path


def read_metrics(path: str) -> Tuple[List[dict], Optional[str]]:
    """The lines of a `metrics.jsonl`, or why they could not be read."""
    if not os.path.isfile(path):
        return [], None
    out = []
    for n, line in enumerate(H.read(path).splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            return out, 'line %d of metrics.jsonl is not JSON' % n
        if not isinstance(item, dict):
            return out, 'line %d of metrics.jsonl is not a JSON object' % n
        out.append(item)
    return out, None


def metric_value(manifest: dict, metric: str) -> Optional[float]:
    """The last value a run wrote for a metric."""
    for line in reversed(manifest.get('metrics', [])):
        value = line.get(metric)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def meets(criterion: dict, value: float) -> bool:
    return value <= criterion['at_most'] if 'at_most' in criterion else value >= criterion['at_least']


def improved(criterion: dict, now_value: float, was: float) -> bool:
    """Whether `now_value` is better than `was`, the way the criterion counts better."""
    return now_value < was if 'at_most' in criterion else now_value > was


def format_command(command: str, fields: Dict[str, str]) -> str:
    try:
        return command.format(**fields)
    except (KeyError, IndexError, ValueError) as err:
        raise H.Refused('E-CONFIG', 'the command has a placeholder this harness cannot fill (%s).  The placeholders are '
                                    '%s.' % (err, ', '.join('{%s}' % p for p in PLACEHOLDERS)))


def argv(command: str, fields: Dict[str, str]) -> List[str]:
    """What is run.  The command is split before the paths go in, so that a path with a space in it
    stays one argument."""
    return [format_command(word, fields) for word in shlex.split(command)]


def seeds_needed(criterion: Optional[dict], count: int) -> int:
    """How many seeds must meet the criterion; refused when that is more than the experiment has."""
    needed = criterion.get('seeds', count) if criterion else count
    if needed > count:
        raise H.Refused('E-CONFIG', 'the criterion asks for %d seeds and the experiment has %d' % (needed, count))
    return needed


def run_seed(run_dir: str, seed: int, command: str, budget: float, fields: Dict[str, str]) -> dict:
    """Run one seed and write its manifest.  Whatever the command did is recorded as it happened."""
    out = os.path.join(run_dir, 'seed-%d' % seed)
    os.makedirs(out)
    text = format_command(command, fields)
    manifest = {'seed': seed, 'command': text, 'out': out, 'started': now()}
    started = time.time()
    with open(os.path.join(out, 'log.txt'), 'w', encoding='utf-8') as log:
        try:
            done = subprocess.run(argv(command, fields), stdout=log, stderr=subprocess.STDOUT, timeout=budget)
            manifest['exit_code'] = done.returncode
            manifest['status'] = 'ran' if done.returncode == 0 else 'failed'
        except subprocess.TimeoutExpired:
            manifest.update({'exit_code': None, 'status': 'timeout', 'error': 'longer than %g seconds' % budget})
        except OSError as err:
            manifest.update({'exit_code': None, 'status': 'failed', 'error': str(err)})
    manifest['seconds'] = round(time.time() - started, 3)
    manifest['finished'] = now()
    metrics, problem = read_metrics(os.path.join(out, 'metrics.jsonl'))
    manifest['metrics'] = metrics
    manifest['final'] = metrics[-1] if metrics else None
    if problem:
        manifest.update({'status': 'failed', 'error': problem})
    elif manifest['status'] == 'ran' and not metrics:
        manifest['status'] = 'no metrics'
    manifest['metric_file'] = 'seed-%d/metrics.jsonl' % seed
    write_json(os.path.join(out, 'manifest.json'), manifest)
    return manifest


def result_of(criterion: Optional[dict], manifests: List[dict]) -> dict:
    """Whether the records meet the criterion.  Nothing is read but the manifests."""
    seeds = []
    for m in manifests:
        value = metric_value(m, criterion['metric']) if criterion else None
        ok = m['status'] == 'ran' and (criterion is None or (value is not None and meets(criterion, value)))
        seeds.append({'seed': m['seed'], 'status': m['status'], 'seconds': m['seconds'], 'metric': value, 'meets': ok})
    needed = seeds_needed(criterion, len(seeds))
    met = sum(1 for s in seeds if s['meets'])
    return {'state': 'pass' if met >= needed else 'fail', 'criterion': criterion, 'needed': needed, 'met': met, 'seeds': seeds}


def baseline_of(path: str, criterion: dict, result: dict) -> Optional[dict]:
    """The same seeds in an earlier run, for a claim of improvement to be read against."""
    rows = []
    for seed in result['seeds']:
        manifest = os.path.join(path, 'seed-%d' % seed['seed'], 'manifest.json')
        if not os.path.isfile(manifest):
            continue
        try:
            was = metric_value(load_json(manifest, 'a manifest of the baseline'), criterion['metric'])
        except H.Refused:
            continue
        if was is None or seed['metric'] is None:
            continue
        rows.append({'seed': seed['seed'], 'baseline': was, 'now': seed['metric'], 'better': improved(criterion, seed['metric'], was)})
    if not rows:
        return None
    return {'run': path, 'seeds': rows, 'better': sum(1 for r in rows if r['better']),
            'worse': sum(1 for r in rows if improved(criterion, r['baseline'], r['now']))}


def report(record: dict, result: dict) -> str:
    """What was run and what came of it, in words, each number naming the file it is read from."""
    task, hashes, criterion = record.get('task'), record['hashes'], result['criterion']
    if criterion and 'at_most' in criterion:
        bound = '`%s` at most %g' % (criterion['metric'], criterion['at_most'])
    elif criterion:
        bound = '`%s` at least %g' % (criterion['metric'], criterion['at_least'])
    else:
        bound = 'a run that completes and writes metrics'
    out = ['# %s' % record['experiment']['name'], '']
    if task and task.get('goal'):
        out += ['**Goal.** %s' % task['goal'], '']
    out += ['**Result: %s.** %d of %d seeds met the criterion (%s%s).' % (
        result['state'], result['met'], len(result['seeds']), bound,
        '' if result['needed'] == len(result['seeds']) else '; %d needed' % result['needed']), '']
    if result.get('void'):
        out += ['**Void.** %s' % result['void'], '']
    out += ['| seed | status | seconds | %s | meets |' % (criterion['metric'] if criterion else 'metrics'),
            '|---|---|---|---|---|']
    for s in result['seeds']:
        out.append('| %d | %s | %g | %s | %s |' % (
            s['seed'], s['status'], s['seconds'], '—' if s['metric'] is None else '%g' % s['metric'],
            'yes' if s['meets'] else 'no'))
    out += ['', 'Each value is the last one written for the metric in `seed-N/metrics.jsonl`. The command, the exit '
           'status and the times are in `seed-N/manifest.json`; everything the command printed is in `seed-N/log.txt`.', '']
    if result.get('baseline'):
        b = result['baseline']
        out += ['**Against the baseline `%s`.** Better on %d of %d seeds the two share, worse on %d.' % (
            b['run'], b['better'], len(b['seeds']), b['worse']), '']
    e = record['experiment']
    out += ['- Program: `%s`, `%s`, as run in `program.ax` (hash `%s`), with %s.' % (
                e['program'], e['function'], hashes['program'],
                'the constants it has in the file' if not record['gate']['constants'] else
                ', '.join('`%s` set to %s' % (k, v['now']) for k, v in sorted(record['gate']['constants'].items()))),
            '- Gates: the program is `done`; the configuration passes; the implementations agreed with the reference '
            'on %d inputs (`test.json`).' % record['test']['cases'],
            '- Model: `model.py`, %s backend, hash `%s`.' % (e.get('backend', 'python'), hashes['model']),
            '- Kernel: %s.' % ', '.join('`%s` %s' % (k, v) for k, v in sorted(hashes['kernel'].items())),
            '- Aleth %s, started %s, commit %s.' % (VERSION, record['started'], record['commit'] or 'unknown'), '']
    return '\n'.join(out)


# ------------------------------------------------------------------ an experiment


def experiment(path: str, runs: str = '.aleth/runs', dry_run: bool = False) -> dict:
    """Take an experiment through its gates and, if they open, run it and record it."""
    config = load_json(path, 'the experiment')
    where = '`%s`' % path
    validate(config, where)
    program, function = config['program'], config['function']
    task, criterion = None, None
    if config.get('task'):
        task = load_json(config['task'], 'the task')
        criterion = criterion_of(task.get('criterion'), 'the task')
        # the same file may be named either way round: relative to where the agent works, or in full
        if os.path.abspath(task.get('program', '')) != os.path.abspath(program) or task.get('function') != function:
            raise H.Refused('E-CONFIG', 'the experiment runs `%s` of `%s`, and the task `%s` is about `%s` of `%s`'
                            % (function, program, config['task'], task.get('function'), task.get('program')))
        if 'criterion' in config and config['criterion'] != criterion:
            raise H.Refused('E-CONFIG', 'the criterion is fixed by the task; the experiment cannot set one of its own')
    elif 'criterion' in config:
        criterion = criterion_of(config['criterion'], where)
    name = config.get('name') or os.path.splitext(os.path.basename(path))[0]
    budget = config.get('budget', {})
    seeds, seconds, backend = config['seeds'], budget.get('seconds_per_seed', 120) if budget else 120, config.get('backend', 'python')
    # the command must be fillable, and the criterion reachable by these seeds, before anything is put on record
    format_command(config['command'], dict({p: 'x' for p in PLACEHOLDERS}, python=sys.executable))
    seeds_needed(criterion, len(seeds))

    # gates 1 and 2: the kernel on the program, then on the program with the configuration in it
    checked = gate(program, config.get('gate', {}).get('constants', {}))
    if checked['state'] != 'passes':
        return {'state': 'refused', 'code': 'E-GATE', 'file': path, 'gate': {k: v for k, v in checked.items() if k != 'source'},
                'message': 'nothing is run: the kernel refuses the program with this configuration in it.'}
    report_checked = K.check_source(checked['source'])
    if function not in report_checked.sigs:
        raise H.Refused('E-FUNCTION', 'nothing is named `%s` in `%s`' % (function, program))
    for lang in sorted({'python', backend}):        # the test runs the python backend; the model is the experiment's
        try:
            Em.implemented(report_checked, lang)
        except Em.EmitError as err:                 # a contract the file declares is not code a backend can run
            raise H.Refused(err.code, 'nothing is run: %s' % err.message)

    run_dir = new_run_dir(runs, name)
    program_path, model_path = os.path.join(run_dir, 'program.ax'), os.path.join(run_dir, 'model.py')
    H.write(program_path, checked['source'])
    record: dict = {'experiment': config, 'task': task, 'started': now(), 'commit': git_commit(),
                    'hashes': {'config': H.digest(H.read(path)), 'program': H.digest(checked['source']),
                               'kernel': kernel_hashes()},
                    'gate': {k: v for k, v in checked.items() if k != 'source'}}
    if task:
        record['hashes']['task'] = H.digest(H.read(config['task']))
    write_json(os.path.join(run_dir, 'experiment.json'), record)

    # gate 3: the implementations compute the checked equations
    try:
        smoke = T.test(program_path, function, cases=SMOKE_CASES, seed=0, seconds=SMOKE_SECONDS)
    except H.Refused as err:                        # the test could not be run at all: the record says so
        record['refused'] = 'the test could not be run: %s' % err.message
        write_json(os.path.join(run_dir, 'experiment.json'), record)
        raise
    write_json(os.path.join(run_dir, 'test.json'), smoke)
    record['test'] = {'cases': smoke.get('cases', 0), 'state': smoke.get('state'),
                      'disagreed': sorted(k for k, v in smoke.get('candidates', {}).items() if v.get('status') == 'disagree')}
    if smoke['state'] != 'done':
        record['refused'] = 'an implementation disagreed with the reference before anything was run'
        write_json(os.path.join(run_dir, 'experiment.json'), record)
        return {'state': 'refused', 'code': 'E-TEST', 'run': run_dir, 'test': record['test'],
                'message': 'nothing is run: %s disagree(s) with the reference. See `test.json` in the run directory.'
                           % ', '.join(record['test']['disagreed'])}
    try:
        model = Em.emit(report_checked, backend, source='program.ax', text=checked['source'],
                        digest=record['hashes']['program'], checked=True)
    except Em.EmitError as err:
        record['refused'] = 'the %s backend cannot translate the program: %s' % (backend, err.message)
        write_json(os.path.join(run_dir, 'experiment.json'), record)
        raise H.Refused(err.code, 'the %s backend cannot translate this program: %s' % (backend, err.message))
    H.write(model_path, model)
    record['hashes']['model'] = file_hash(model_path)
    fields = {'python': sys.executable, 'model': model_path, 'program': program_path, 'run': run_dir, 'config': path}
    script = shlex.split(config['command'])[1:2]                       # `python script.py …`: the script is on record too
    if script and os.path.isfile(script[0]):
        record['hashes']['script'] = file_hash(script[0])
    write_json(os.path.join(run_dir, 'experiment.json'), record)
    if dry_run:
        commands = [format_command(config['command'], dict(fields, seed=str(s), out=os.path.join(run_dir, 'seed-%d' % s)))
                    for s in seeds]
        return {'state': 'ready', 'run': run_dir, 'gates': ['check', 'gate', 'test'], 'test': record['test'],
                'seeds': seeds, 'commands': commands, 'hashes': record['hashes']}

    # gate 4: each seed, by the command, under the budget, on record
    manifests = []
    for seed in seeds:
        manifests.append(run_seed(run_dir, seed, config['command'], seconds,
                                  dict(fields, seed=str(seed), out=os.path.join(run_dir, 'seed-%d' % seed))))
    if kernel_hashes() != record['hashes']['kernel']:
        record['void'] = 'a kernel file changed while the experiment ran, so what was checked is not what is checked now'

    # gate 5: the records against the criterion
    result = result_of(criterion, manifests)
    result['baseline'] = baseline_of(config['baseline'], criterion, result) if config.get('baseline') and criterion else None
    result['void'] = record.get('void')
    if record.get('void'):
        result['state'] = 'void'
    result['finished'] = now()
    write_json(os.path.join(run_dir, 'result.json'), result)
    record['result'] = result['state']
    write_json(os.path.join(run_dir, 'experiment.json'), record)
    H.write(os.path.join(run_dir, 'report.md'), report(record, result))
    return {'state': result['state'], 'run': run_dir, 'name': name, 'seeds': result['seeds'], 'criterion': criterion,
            'met': result['met'], 'needed': result['needed'], 'void': result['void'], 'baseline': result['baseline'],
            'report': os.path.join(run_dir, 'report.md'), 'hashes': record['hashes']}
