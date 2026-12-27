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
check_state examples/gradient.ax done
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
         examples/hyper.ax examples/mlp.ax examples/attention.ax examples/rmsnorm.ax examples/gradient.ax; do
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

say "equations"
# `aleth show` writes every definition as an equation, with what it needs, gives and trusts.  The
# reference document is generated from the programs, and has to be what they would generate now.
python3 -m aleth show --prelude examples/*.ax --format md --output docs/reference.md --check >/dev/null \
    || { echo "STALE: docs/reference.md.  Run: aleth show --prelude examples/*.ax --format md --output docs/reference.md"; exit 1; }
python3 -m aleth show examples/attention.ax examples/gradient.ax --format latex > "$work/reference.tex"
grep -q 'begin{align\*}' "$work/reference.tex" || { echo "no equations in the LaTeX"; exit 1; }
echo "every definition is written out as an equation; docs/reference.md is current"

say "differential test"
# Each implementation is compared with the reference on inputs drawn at random and checked
# against the signature first.  They have to agree.
for spec in "sign.ax sign" "clamp.ax clamp" "fact.ax fact" "mlp.ax mlp" "attention.ax attend" "rmsnorm.ax rmsnorm" "gradient.ax train"; do
    python3 -m aleth test "examples/${spec% *}" "${spec#* }" --cases 40 > "$work/test.json" \
        || { echo "DISAGREEMENT: $spec"; python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("counterexample"))' "$work/test.json"; exit 1; }
done
echo "the implementations agree with the reference on inputs the proof allows"
# An implementation with a mistake in it is caught, with an input that can be run again.
printf 'def attend(T, D, q, k, v):\n    return v\n' > "$work/wrong.py"
python3 -m aleth test examples/attention.ax attend --impl "$work/wrong.py" --cases 40 > "$work/wrong.json" \
    && { echo "a wrong implementation was not caught"; exit 1; }
python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); sys.exit(0 if r["state"] == "errors" and r["counterexample"] else 1)' "$work/wrong.json" \
    || { echo "the disagreement was not reported with an input"; exit 1; }
# What the kernel proves over the real numbers, and what a machine does.  `exp` has the contract
# `r > 0`; in float64, exp(-800) is exactly 0.  The test has to say so.
printf 'f : ℝ → {r : ℝ | r > 0}\nf x ≔ exp x\n' > "$work/exp.ax"
python3 -m aleth test "$work/exp.ax" f --cases 0 --input '[-800.0]' > "$work/exp.json"
python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); sys.exit(0 if r["state"] == "done" and [w["code"] for w in r["warnings"]] == ["W-FLOAT", "W-FLOAT"] else 1)' "$work/exp.json" \
    || { echo "a proved condition that fails in float arithmetic was not reported"; exit 1; }
echo "a wrong implementation is caught with the input that breaks it; float arithmetic is probed"

say "experiment harness"
# A configuration goes through the kernel first.
python3 -m aleth gate examples/gradient.ax --set rate=0.3 > "$work/gate.json" \
    && { echo "the gate accepted a learning rate that diverges"; exit 1; }
python3 -m aleth experiment experiments/linear-regression.json --runs "$work/runs" > "$work/experiment.json" \
    || { echo "EXPERIMENT FAILED"; cat "$work/experiment.json"; exit 1; }
python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); sys.exit(0 if r["state"] == "pass" and r["met"] == r["needed"] == 3 else 1)' "$work/experiment.json" \
    || { echo "the experiment did not pass as its task says it should"; exit 1; }
# One epoch does not learn enough.  The criterion is the task's, so the run is recorded as a failure.
python3 - "$work" <<'PY'
import json, sys
config = json.load(open('experiments/linear-regression.json', encoding='utf-8'))
config['command'] += ' --epochs 1'
json.dump(config, open(sys.argv[1] + '/one-epoch.json', 'w', encoding='utf-8'))
PY
python3 -m aleth experiment "$work/one-epoch.json" --runs "$work/runs" > "$work/one-epoch.json.out" \
    && { echo "one epoch passed a criterion it should fail"; exit 1; }
python3 -m aleth experiment experiments/linear-regression.json --runs "$work/runs" --dry-run > "$work/dry.json"
echo "an experiment is gated, tested, run on record, and judged by the criterion its task fixed"

say "cli"
python3 -m aleth --version

printf '\nCI: all green\n'
