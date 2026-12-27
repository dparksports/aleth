"""Differential testing: does an implementation compute the checked equations?

Not part of the kernel.  Nothing here decides whether a program is right; that is the kernel's
work, and it is finished before this module runs.  What this does is take a program the kernel
has accepted and compare, input by input, what different implementations compute:

  python           the code `aleth emit` writes.  It runs the interpreter's own runtime, so it
                   has to agree exactly; a disagreement is a bug in the generator.
  python-checked   the same with `--checked`: the conditions are asserted on every input.
  torch            the PyTorch backend, when PyTorch is installed.
  impl             an implementation of the scientist's own (`--impl`): the code a program was
                   transcribed from, or a fast one written by hand.

Alongside them, a probe of the arithmetic: the same program computed in emulated single
precision, every operation and every primitive rounded to float32.  It shows where a condition
the kernel proved over the real numbers stops holding on a machine.

The inputs are drawn at random and each is checked against the signature before it is used, so
an input that breaks an implementation is an input the proof allows.  A disagreement is reported
with that input, in Aleth's notation, ready for `aleth run`.
"""
import contextlib
import importlib.util
import json
import math
import os
import random
import signal
import struct
import sys
import threading
import time
from decimal import Decimal
from typing import Callable, Dict, List, Optional, Tuple

from aleth import emit as Em
from aleth import eval as E
from aleth import helpers as H
from aleth import kernel as K
from aleth import syntax as Sx

# Values an experiment is likely to meet, and, rarely, a few it had better survive: powers of ten
# from 1e-30 to 1e30, both signs, and the neighbourhood where float32 overflows.  Most inputs stay
# ordinary, so that the error reported for single precision is the error of a typical computation.
REAL_POOL = [0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.1, -0.1, 10.0, -10.0, 100.0, -100.0,
             1e-3, -1e-3, 1e-6, -1e-6]
EXTREME = [1e20, -1e20, 1e-20, -1e-20, 1e30, -1e30, 1e-30, -1e-30, 88.0, 89.0, -89.0, -800.0]
INT_POOL = [0, 1, 2, 3, 4, 5, -1, -2, -3, 6, -5, 8, -8, 9, -9]

# ------------------------------------------------------------------ single precision


def round32(x: float) -> float:
    """`x` rounded to the nearest float32; beyond that range, an infinity of its sign."""
    try:
        return struct.unpack('<f', struct.pack('<f', x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _quotient(a: float, b: float) -> float:
    """A division by zero as IEEE 754 has it: a signed infinity, or not-a-number for 0 over 0."""
    if a == 0 or a != a:
        return math.nan
    q = math.copysign(math.inf, a)
    return -q if math.copysign(1.0, b) < 0 else q


class Single(float):
    """A real number carried through Python's operators and rounded to float32 after each one."""

    __slots__ = ()

    def __new__(cls, v: float) -> 'Single':
        return float.__new__(cls, round32(float(v)))

    def __add__(self, other: object) -> 'Single':
        return Single(float.__add__(self, other))

    def __radd__(self, other: object) -> 'Single':
        return Single(float.__radd__(self, other))

    def __sub__(self, other: object) -> 'Single':
        return Single(float.__sub__(self, other))

    def __rsub__(self, other: object) -> 'Single':
        return Single(float.__rsub__(self, other))

    def __mul__(self, other: object) -> 'Single':
        return Single(float.__mul__(self, other))

    def __rmul__(self, other: object) -> 'Single':
        return Single(float.__rmul__(self, other))

    def __truediv__(self, other: object) -> 'Single':
        try:
            return Single(float.__truediv__(self, other))
        except ZeroDivisionError:
            return Single(_quotient(float(self), float(other)))

    def __rtruediv__(self, other: object) -> 'Single':
        try:
            return Single(float.__rtruediv__(self, other))
        except ZeroDivisionError:
            return Single(_quotient(float(other), float(self)))

    def __neg__(self) -> 'Single':
        return Single(-float(self))

    def __abs__(self) -> 'Single':
        return Single(abs(float(self)))


class _Math32:
    """`math` in single precision: the result of every function is rounded to float32."""

    def __getattr__(self, name: str) -> object:
        function = getattr(math, name)
        if name == 'floor':
            return lambda x: math.floor(float(x))

        def call(x, *rest):
            return Single(function(float(x), *[float(r) for r in rest]))
        return call


# The Python runtime with `math` in single precision.  The interpreter runs these functions
# while `single_precision` holds, so a float32 run differs from a float64 run in the rounding
# alone: it is the same program, read the same way.
_SINGLE: Dict[str, object] = {'math': _Math32()}
exec(compile((Em.RUNTIME_HEADER + '\n\n' + Em.RUNTIME_HELPERS).replace('import math\n', ''),
             '<aleth runtime, single precision>', 'exec'), _SINGLE)


def _single_prim(function: Callable) -> Callable:
    """A primitive of the interpreter as it computes in single precision: the function of the same
    name in the single-precision runtime, a function of `math` rounded, or a builtin rounded."""
    name = getattr(function, '__name__', '')
    if getattr(function, '__module__', None) == 'math':
        return getattr(_SINGLE['math'], name)
    bound = next((key for key, value in E.RUNTIME.items() if value is function), None)
    if bound is not None and bound in _SINGLE:
        return _SINGLE[bound]
    return lambda *args: Single(function(*[float(a) for a in args]))


SINGLE_PRIMS: Dict[str, object] = {name: _single_prim(fn) for name, fn in E.PRIMS.items()}


def single(value: object) -> object:
    """A value with every real number in it rounded to float32."""
    if isinstance(value, float):
        return Single(value)
    if isinstance(value, list):
        return [single(x) for x in value]
    return value


@contextlib.contextmanager
def single_precision():
    """While it holds, the interpreter's primitives compute in single precision."""
    saved = E.PRIMS
    E.PRIMS = SINGLE_PRIMS
    try:
        yield
    finally:
        E.PRIMS = saved


# ------------------------------------------------------------------ values


def plain(value: object) -> object:
    """A result as plain lists and numbers, whatever produced it (a tensor's `tolist` is used)."""
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, list):
        return [plain(x) for x in value]
    if isinstance(value, float):
        return float(value)
    return value


def aleth_text(value: object) -> str:
    """A value in Aleth's notation, as `aleth run` reads an argument."""
    if isinstance(value, bool):
        return '⊤' if value else '⊥'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:
            return 'not-a-number'
        if value in (math.inf, -math.inf):
            return '∞' if value > 0 else '−∞'
        text = repr(value)
        if 'e' in text or 'E' in text:                   # the notation has plain decimals only
            text = format(Decimal(text), 'f')
        if '.' not in text:                              # and a real is written with a dot, or it reads as an integer
            text += '.0'
        return '−' + text[1:] if text.startswith('-') else text
    if isinstance(value, list):
        return '⟨%s⟩' % ', '.join(aleth_text(x) for x in value)
    return json.dumps(value)


def shell(text: str) -> str:
    """An argument as a shell takes it: quoted when it has a space in it."""
    return "'%s'" % text if ' ' in text else text


def command(path: str, name: str, args: List[object]) -> str:
    """`aleth run` for one input."""
    return 'aleth run %s %s -- %s' % (path, name, ' '.join(shell(aleth_text(a)) for a in args))


def compare(reference: object, got: object, rtol: float, atol: float) -> Tuple[bool, float, float]:
    """(whether `got` is `reference` within the tolerance, the largest absolute difference, the
    largest difference relative to the reference)."""
    if isinstance(reference, list) or isinstance(got, list):
        if not (isinstance(reference, list) and isinstance(got, list) and len(reference) == len(got)):
            return False, math.inf, math.inf
        ok, worst, relative = True, 0.0, 0.0
        for a, b in zip(reference, got):
            good, size, rel = compare(a, b, rtol, atol)
            ok = ok and good
            worst, relative = max(worst, size), max(relative, rel)
        return ok, worst, relative
    if isinstance(reference, float) or isinstance(got, float):
        try:
            a, b = float(reference), float(got)
        except (TypeError, ValueError):
            return False, math.inf, math.inf
        if a != a and b != b:
            return True, 0.0, 0.0
        if math.isinf(a) or math.isinf(b):
            same = a == b
            return same, 0.0 if same else math.inf, 0.0 if same else math.inf
        size = abs(a - b)
        relative = size / abs(a) if a else (0.0 if size == 0 else math.inf)
        return size <= atol + rtol * abs(a), size, relative
    return reference == got, 0.0, 0.0


# ------------------------------------------------------------------ sampling inputs


class Unsampleable(Exception):
    """No admissible input was found within the limits."""

    def __init__(self, name: Optional[str], tau: Sx.Type, size: int) -> None:
        super().__init__('no value of type `%s` was found for `%s`, with sequences of at most %d elements and '
                         '%d attempts.  The condition may be hard to meet by chance, or the limit too small '
                         '(`--size`).' % (Sx.show_type(tau), name or '_', size, ATTEMPTS))
        self.name, self.tau = name, tau


ATTEMPTS = 1500                  # proposals for one input before the sampler gives up
_FAIL, _UNKNOWN = object(), object()


def _propose(report: K.Report, tau: Sx.Type, env: Dict[str, object], rng: random.Random, size: int,
             dimension: bool) -> object:
    """One candidate value of type `tau`; `_FAIL` when the shape alone rules it out."""
    if isinstance(tau, Sx.TyRefine):
        return _propose(report, tau.base, env, rng, size, dimension)
    b = K.base(tau)
    if isinstance(b, Sx.TyVec):
        try:
            n = E.ev(b.n, env, report, 0)
        except E.Fault:
            return _FAIL
        if not isinstance(n, int) or n < 0 or n > size:
            return _FAIL
        out = []
        for _ in range(n):
            x = _propose(report, b.elem, env, rng, size, dimension)
            if x is _FAIL:
                return _FAIL
            out.append(x)
        return out
    if b is Sx.INT:
        return rng.randint(1, size) if dimension else (rng.choice(INT_POOL) if rng.random() < 0.7 else rng.randint(-9, 9))
    if b is Sx.REAL:
        r = rng.random()
        if r < 0.5:
            return rng.choice(REAL_POOL)
        if r < 0.9:
            return rng.uniform(-3.0, 3.0)
        if r < 0.98:
            return rng.gauss(0.0, 1.0)
        return rng.choice(EXTREME)
    if b is Sx.BOOL:
        return rng.random() < 0.5
    if b is Sx.STR:
        return rng.choice(['', 'a', 'ab'])
    return _FAIL


def _check(value: object, tau: Sx.Type, env: Dict[str, object], report: K.Report) -> object:
    """None when `value` is of type `tau`; why not, as the interpreter puts it; `_UNKNOWN` when a
    condition cannot be evaluated yet, because it mentions a name that has no value."""
    try:
        return E.conforms(value, tau, env, report)
    except E.Fault:
        return _UNKNOWN


def arguments(report: K.Report, name: str, rng: random.Random, size: int) -> Tuple[List[object], Sx.Type]:
    """One admissible input of `name`: (the arguments, the type of its result).  Values are
    proposed in order; then any that fails its condition is proposed again with every name bound,
    because a condition may mention a parameter that comes after it, as `lo ≤ hi` does."""
    params, result = K.flatten(report.sigs[name])
    lengths = K.length_vars(report.sigs[name])
    names = [p for p, _ in params]
    values: List[object] = [None] * len(params)
    left = ATTEMPTS

    def propose(i: int, env: Dict[str, object]) -> None:
        nonlocal left
        tau = params[i][1]
        while left > 0:
            left -= 1
            v = _propose(report, tau, env, rng, size, names[i] in lengths)
            if v is not _FAIL:
                why = _check(v, tau, env, report)
                if why is None or why is _UNKNOWN:
                    values[i] = v
                    return
        raise Unsampleable(names[i], tau, size)

    env: Dict[str, object] = {}
    for i in range(len(params)):                      # in order: a length may use the names before it
        propose(i, env)
        if names[i] is not None:
            env[names[i]] = values[i]
    bad = list(range(len(params)))
    while left > 0:
        env = {n: v for n, v in zip(names, values) if n is not None}
        bad = [i for i in range(len(params)) if _check(values[i], params[i][1], env, report) is not None]
        if not bad:
            return list(values), result
        i = rng.choice(bad)
        propose(i, env)                               # again, now that every name has a value
        for j in range(i + 1, len(params)):           # and whatever was built on it
            if names[i] in Sx.type_vars(params[j][1]):
                propose(j, env)
    raise Unsampleable(names[bad[0]] if bad else None, params[bad[0]][1] if bad else Sx.REAL, size)


def finite(value: object) -> bool:
    """Whether every number in a value is finite."""
    if isinstance(value, list):
        return all(finite(x) for x in value)
    return not isinstance(value, float) or math.isfinite(value)


def zeroed(reference: object, value: object) -> bool:
    """Whether some number that was not zero became exactly zero."""
    if isinstance(reference, list) and isinstance(value, list):
        return any(zeroed(a, b) for a, b in zip(reference, value))
    return isinstance(reference, float) and reference != 0 and value == 0

# ------------------------------------------------------------------ the test


class _TimedOut(Exception):
    """Raised inside a computation that used up its time."""


@contextlib.contextmanager
def cutoff(seconds: float):
    """While it holds, a computation that runs longer than `seconds` is cut off with `_TimedOut`.
    A program may recurse for longer than anyone wants to wait (Ackermann does), and a test that
    cannot stop is no test.  It needs the main thread of a Unix-like system; elsewhere there is no limit."""
    usable = seconds > 0 and hasattr(signal, 'setitimer') and threading.current_thread() is threading.main_thread()
    if not usable:
        yield
        return

    def alarm(signum, frame):
        raise _TimedOut()
    previous = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)




def load(code: str) -> dict:
    """The namespace of generated code."""
    space: dict = {}
    exec(compile(code, '<generated>', 'exec'), space)
    return space


def implementation(spec: str, default: str) -> Tuple[Callable, str, str]:
    """(the function, its name, its file) for `PATH[:NAME]`: an implementation written by hand."""
    path, _, name = spec.partition(':')
    name = name or default
    if not os.path.isfile(path):
        raise H.Refused('E-IMPL', 'there is no implementation at `%s`' % path)
    module_spec = importlib.util.spec_from_file_location('aleth_implementation', path)
    if module_spec is None or module_spec.loader is None:
        raise H.Refused('E-IMPL', '`%s` is not a Python file' % path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not callable(getattr(module, name, None)):
        raise H.Refused('E-IMPL', '`%s` does not define a function `%s`' % (path, name))
    return getattr(module, name), name, path


def fixed_inputs(texts: List[str], report: K.Report, name: str) -> List[Tuple[List[object], Sx.Type]]:
    """Inputs given as JSON lists of arguments, each checked against the signature before it is used."""
    params, result = K.flatten(report.sigs[name])
    out = []
    for text in texts:
        try:
            args = json.loads(text)
        except ValueError as err:
            raise H.Refused('E-INPUT', 'an input must be a JSON list of arguments (%s): %s' % (err, text))
        if not isinstance(args, list) or len(args) != len(params):
            raise H.Refused('E-INPUT', '`%s` takes %d argument(s); the input `%s` is not a list of that many'
                            % (name, len(params), text))
        env: Dict[str, object] = {}
        for k, ((pname, tau), value) in enumerate(zip(params, args)):
            why = _check(value, tau, env, report)
            if why is not None:
                raise H.Refused('E-INPUT', 'argument %d of the input `%s` is not admissible: %s' % (k + 1, text, why))
            if pname is not None:
                env[pname] = value
        out.append((args, result))
    return out


def torch_module() -> Optional[object]:
    try:
        import torch  # noqa: F401  (present only where it is installed)
        return torch
    except ImportError:
        return None


def test(path: str, name: str, cases: int = 100, seed: int = 1, size: int = 5, rtol: float = 1e-9,
         atol: float = 1e-9, impl: Optional[str] = None, seconds: float = 120.0, per_case: float = 5.0,
         inputs: Optional[List[str]] = None) -> dict:
    """Compare the implementations of `name` on `cases` admissible inputs, after the inputs given
    in `inputs` (JSON lists of arguments).  No input is given more than `per_case` seconds, and no
    more inputs are drawn once `seconds` have been used."""
    started = time.time()
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 20000))            # as the command line does: a recursive program needs the room
    try:
        return _test(path, name, cases, seed, size, rtol, atol, impl, seconds, per_case, inputs, started)
    finally:
        sys.setrecursionlimit(limit)


def _test(path: str, name: str, cases: int, seed: int, size: int, rtol: float, atol: float, impl: Optional[str],
          seconds: float, per_case: float, inputs: Optional[List[str]], started: float) -> dict:
    src = H.read(path)
    digest = H.digest(src)
    report = K.check_source(src)
    out: dict = {'file': path, 'hash': digest, 'function': name, 'seed': seed, 'size': size, 'rtol': rtol, 'atol': atol}
    if report.state != 'done':
        out.update(report.to_dict(path, digest))
        out['message'] = 'nothing is tested: a program is run only once its report says `done`.'
        return out
    if name not in report.sigs:
        raise H.Refused('E-FUNCTION', 'nothing is named `%s`' % name)
    rng = random.Random(seed)
    params = K.flatten(report.sigs[name])[0]
    is_constant = name in report.consts
    fixed = fixed_inputs(inputs or [], report, name)

    def generated(lang: str, checked: bool = False) -> Callable:
        """The function `aleth emit` writes, as one that takes a list of arguments."""
        space = load(Em.emit(report, lang, source=path, text=src, digest=digest, checked=checked))
        return (lambda args: space[name]) if is_constant else (lambda args: space[name](*args))

    torch = torch_module()
    try:
        candidates: List[Tuple[str, Callable]] = [('python', generated('python')), ('python-checked', generated('python', True))]
        if torch is not None:
            space = load(Em.emit(report, 'torch', source=path, text=src, digest=digest))
            target = space[name]

            def in_torch(args: List[object], target=target, space=space, torch=torch) -> object:
                if is_constant:
                    return space[name]
                return target(*[torch.tensor(a, dtype=torch.float64) if isinstance(a, list) else a for a in args])
            candidates.append(('torch', in_torch))
    except Em.EmitError as err:            # the kernel accepted it, and a backend cannot translate it: a contract, not code
        raise H.Refused(err.code, 'nothing is tested: %s' % err.message)
    own = implementation(impl, name) if impl else None
    if own is not None:
        candidates.append(('impl', lambda args, f=own[0]: f(*args)))

    results: Dict[str, dict] = {}
    counterexample: Optional[dict] = None
    violations: List[dict] = []
    non_finite: List[str] = []
    underflowed: List[str] = []
    failures: List[dict] = []
    warnings: List[dict] = []
    ran = 0
    stopped = ''
    for k in range(len(fixed) + cases):
        if k < len(fixed):
            args, result = fixed[k]
        else:
            if time.time() - started > seconds:
                stopped = 'the time budget of %g seconds was used after %d of %d inputs (`--seconds`).' % (
                    seconds, k - len(fixed), cases)
                break
            try:
                args, result = arguments(report, name, rng, size)
            except Unsampleable as err:
                raise H.Refused('E-SAMPLE', str(err))
        try:
            with cutoff(per_case):
                try:
                    reference = plain(E.run(report, name, args)[0])
                except (E.Fault, RecursionError) as err:      # the reference itself could not run an allowed input
                    warnings.append({'code': 'W-RUN', 'symbol': name, 'at': None,
                                     'message': 'the interpreter could not run an input the signature allows (%s): %s'
                                                % (command(path, name, args), getattr(err, 'message', type(err).__name__))})
                    continue
                ran += 1
                for title, target in candidates:
                    entry = results.setdefault(title, {'status': 'agree', 'cases': 0, 'max_abs_error': 0.0, 'max_rel_error': 0.0})
                    if entry['status'] == 'disagree':
                        continue
                    entry['cases'] += 1
                    try:
                        value: object = plain(target(list(args)))
                    except AssertionError as err:            # only the checked build asserts
                        entry['status'] = 'failed'
                        entry['failures'] = entry.get('failures', 0) + 1
                        entry.setdefault('first', {'command': command(path, name, args), 'message': str(err), 'result': reference})
                        continue
                    except _TimedOut:
                        raise                                      # not the implementation's fault: the clock's
                    except Exception as err:  # noqa: BLE001  whatever an implementation did wrong is its report
                        value = err
                    ok, size_abs, rel = compare(reference, value, rtol, atol)
                    entry['max_abs_error'] = max(entry['max_abs_error'], size_abs if math.isfinite(size_abs) else 0.0)
                    entry['max_rel_error'] = max(entry['max_rel_error'], rel if math.isfinite(rel) else 0.0)
                    if not ok:
                        entry['status'] = 'disagree'
                        if counterexample is None:
                            counterexample = {'candidate': title, 'command': command(path, name, args),
                                              'arguments': args, 'reference': reference,
                                              'value': '%s: %s' % (type(value).__name__, value) if isinstance(value, Exception)
                                              else value}
                # the probe: the same program in emulated float32
                args32 = single(args)
                env32 = {p: v for (p, _), v in zip(params, args32) if p is not None}
                with single_precision():
                    try:
                        value32 = plain(E.run(report, name, args32)[0])
                        why = E.conforms(value32, result, env32, report)
                    except E.Fault as err:
                        value32, why = None, err.message
                probe = results.setdefault('float32', {'status': 'holds', 'cases': 0, 'max_abs_error': 0.0, 'max_rel_error': 0.0,
                                                       'non_finite': 0, 'underflowed': 0, 'violations': 0})
                probe['cases'] += 1
                if why is not None:
                    probe['violations'] += 1
                    probe['status'] = 'violated'
                    violations.append({'command': command(path, name, args), 'arguments': args, 'result': reference,
                                       'result in float32': value32, 'why': why})
                elif not finite(value32):
                    probe['non_finite'] += 1
                    non_finite.append(command(path, name, args))
                else:
                    _, size_abs, rel = compare(reference, value32, rtol, atol)
                    probe['max_abs_error'] = max(probe['max_abs_error'], size_abs)
                    probe['max_rel_error'] = max(probe['max_rel_error'], rel if math.isfinite(rel) else 0.0)
                    if zeroed(reference, value32):
                        probe['underflowed'] += 1
                        underflowed.append(command(path, name, args))
        except _TimedOut:
            warnings.append({'code': 'W-RUN', 'symbol': name, 'at': None,
                             'message': 'an input took longer than %g seconds to compute and was skipped (%s).  Raise it '
                                        'with `--seconds-per-case`, or draw smaller inputs with `--size`.'
                                        % (per_case, command(path, name, args))})
    if torch is None:
        results['torch'] = {'status': 'skipped', 'message': 'PyTorch is not installed, so the torch backend was not run.'}
    if own is not None:
        results['impl'].update({'path': own[2], 'name': own[1]})

    out['cases'] = ran
    out['given'] = [a for a, _ in fixed]
    out['seconds'] = round(time.time() - started, 3)
    out['stopped'] = stopped
    out['candidates'] = results
    out['counterexample'] = counterexample
    for title, entry in results.items():
        if entry['status'] == 'failed':
            failures.append(entry['first'])
            warnings.append({'code': 'W-FLOAT', 'symbol': name, 'at': None,
                             'message': 'the result condition of `%s` did not hold in float64 on %d of %d inputs.  '
                                        'The first: %s' % (name, entry['failures'], entry['cases'], entry['first']['command'])})
    if violations:
        warnings.append({'code': 'W-FLOAT', 'symbol': name, 'at': None,
                         'message': 'proved over the real numbers, and false in float32: the result of `%s` did not '
                                    'satisfy its type on %d of %d inputs.  The first (%s): %s'
                                    % (name, len(violations), ran, violations[0]['why'], violations[0]['command'])})
    probe = results['float32']
    if probe['non_finite']:
        warnings.append({'code': 'W-FLOAT', 'symbol': name, 'at': None,
                         'message': 'in emulated float32 the result of `%s` was infinite or not a number on %d of %d '
                                    'inputs.  The first: %s' % (name, probe['non_finite'], ran, non_finite[0])})
    if probe['underflowed']:
        warnings.append({'code': 'W-FLOAT', 'symbol': name, 'at': None,
                         'message': 'in emulated float32 a number that float64 kept became exactly zero on %d of %d '
                                    'inputs of `%s`.  The first: %s' % (probe['underflowed'], ran, name, underflowed[0])})
    out['float32'] = probe
    out['violations'] = violations[:5]
    out['non_finite'] = non_finite[:5]
    out['underflowed'] = underflowed[:5]
    out['failed conditions'] = failures[:5]
    out['warnings'] = warnings
    disagreed = sorted(title for title, entry in results.items() if entry['status'] == 'disagree')
    out['state'] = 'errors' if disagreed else 'done'
    out['advice'] = ('%s disagrees with the reference on an input the proof allows. Run the counterexample with '
                     '`aleth run` and read it.' % ', '.join(disagreed)) if disagreed else \
                    '%d admissible inputs; every implementation that ran agrees with the reference.' % ran
    return out
