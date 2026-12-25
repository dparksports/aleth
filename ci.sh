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
echo "all examples report their expected state"

say "cli"
python3 -m aleth --version

printf '\nCI: all green\n'
