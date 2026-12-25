#!/bin/sh
# Local CI for Aleth. Everything the release requires, with no network and no
# third-party tools. Anything not green blocks the release. Date-versioned:
# tag vYYYY.MM.DD only when this script passes.
set -eu
cd "$(dirname "$0")"

say() { printf '\n== %s ==\n' "$1"; }

say "compile"
python3 -m compileall -q aleth tests

say "tests"
python3 -m unittest discover -s tests

say "canonical notation"
for f in examples/*.ax; do
    python3 -m aleth fmt --check "$f" >/dev/null || { echo "NOT CANONICAL: $f"; exit 1; }
done
echo "all examples in canonical notation"

say "expected report states"
check_state() {
    actual=$(python3 -m aleth check --no-memory "$1" | python3 -c 'import json,sys; print(json.load(sys.stdin)["state"])')
    if [ "$actual" != "$2" ]; then
        echo "$1: expected $2, got $actual"
        exit 1
    fi
}
check_state examples/sign.ax   done
check_state examples/clamp.ax  done
check_state examples/fact.ax   done
check_state examples/halve.ax  done
check_state examples/ack.ax    done
check_state examples/ratio.ax  errors
check_state examples/bucket.ax errors
check_state examples/logic.ax  errors
check_state examples/holes.ax  goals
check_state examples/hyper.ax      done
check_state examples/mlp.ax        done
check_state examples/attention.ax  done
check_state examples/rmsnorm.ax   done
check_state examples/numbers.ax    errors
check_state examples/positivity.ax errors
check_state examples/shapes.ax     errors
echo "all examples report their expected state"

say "code generation"
# Every finished program is emitted for both backends and must be valid Python.  The Python
# backend must also give the same answer as the interpreter.  (The PyTorch backend is checked
# only this far: PyTorch is not part of this toolchain.)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for f in examples/sign.ax examples/clamp.ax examples/fact.ax examples/halve.ax examples/ack.ax \
         examples/hyper.ax examples/mlp.ax examples/attention.ax examples/rmsnorm.ax; do
    for lang in python torch; do
        out="$work/$(basename "$f" .ax)_$lang.py"
        python3 -m aleth emit "$f" --lang "$lang" --output "$out" >/dev/null || { echo "EMIT FAILED: $f ($lang)"; exit 1; }
        python3 -c 'import sys; compile(open(sys.argv[1], encoding="utf-8").read(), sys.argv[1], "exec")' "$out" \
            || { echo "NOT VALID PYTHON: $f ($lang)"; exit 1; }
    done
done
echo "every finished program is emitted for both backends"
compare() {
    # $1 program, $2 function, rest: arguments.  The interpreter and the emitted code must agree.
    f=$1; fn=$2; shift 2
    ran=$(python3 -m aleth run "$f" "$fn" -- "$@" | python3 -c 'import json,sys; print(json.dumps([json.load(sys.stdin)["result"]]))')
    gen=$(PYTHONPATH=. python3 - "$work/$(basename "$f" .ax)_python.py" "$fn" "$@" <<'PY'
import importlib.util, json, sys
from aleth.helpers import parse_argument
path, name, *args = sys.argv[1:]
spec = importlib.util.spec_from_file_location("generated", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
target = getattr(module, name)                 # a function is called; a constant is read
values = [parse_argument(a) for a in args]     # arguments are written in Aleth's notation, as for `run`
print(json.dumps([target(*values) if callable(target) else target]))
PY
)
    if [ "$ran" != "$gen" ]; then
        echo "DISAGREE: $f $fn $*"
        echo "  interpreter: $ran"
        echo "  emitted:     $gen"
        exit 1
    fi
}
compare examples/sign.ax sign -5
compare examples/fact.ax fact 6
compare examples/hyper.ax head_dim
compare examples/mlp.ax mlp 2 2 1 '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨0.5, −0.5⟩' '⟨⟨1.0, 1.0⟩⟩' '⟨0.1⟩' '⟨2.0, 3.0⟩'
compare examples/attention.ax attend 2 2 '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨⟨1.0, 2.0⟩, ⟨3.0, 4.0⟩⟩'
compare examples/rmsnorm.ax rmsnorm 2 0.001 '⟨3.0, 4.0⟩'
echo "the emitted code agrees with the interpreter"
assumed=$(python3 -m aleth check --no-memory examples/rmsnorm.ax | python3 -c 'import json,sys; print(json.load(sys.stdin).get("assumed"))')
[ "$assumed" = "['sum']" ] || { echo "rmsnorm.ax should report what it assumes (got: $assumed)"; exit 1; }
echo "a contract the file adds is reported as assumed"

say "cli"
python3 -m aleth --version

printf '\nCI: all green\n'
