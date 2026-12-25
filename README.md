# Aleth (working name)

A small programming language written in mathematical notation, built around branch
conditions and logic, with a checker that an agent can work with.

Current version: **2026.12.25** (date versioning). Licensed under [Apache-2.0](LICENSE).

<p align="center">
  <img src="docs/notation.svg" alt="Aleth notation at a glance" width="820">
</p>

The name is a placeholder. Rename it freely.

* Runs on Python 3.9 or newer with nothing else to install.
* Standard library only. No packages, no Homebrew, no network.

## The idea in one example

```
div : (x : ℤ) → (y : ℤ | y ≠ 0) → ℤ
div x y ≔ x / y

ratio : (a : ℤ) → (b : ℤ) → ℤ
ratio a b ≔ div a b
```

`aleth check` on this file does not say "type error". It says what is missing, and
names an input that breaks the program:

```json
{
  "state": "errors",
  "diagnostics": [
    {
      "code": "E-COND",
      "message": "`b` (to be passed as argument 2 of `div`) must satisfy `b ≠ 0`, and that does not follow from what is known here.",
      "symbol": "ratio",
      "at": {"line": 8, "col": 19, "end_line": 8, "end_col": 20},
      "needed": "b ≠ 0",
      "known": [],
      "counterexample": {"a": 0, "b": 0},
      "repairs": [
        {"id": "r2", "kind": "split", "condition": "b ≠ 0", "new_hole": "h_1",
         "apply": "aleth repair examples/ratio.ax --code E-COND --at 8:19 --with r2 --expect-hash sha256:…"},
        {"id": "r1", "kind": "guard", "description": "make the condition part of the guard of the enclosing clause …"}
      ]
    }
  ],
  "goals": [],
  "hash": "sha256:…"
}
```

Running the printed `apply` command rewrites the clause into an explicit branch:

```
ratio a b ≔ if b ≠ 0 then div a b else ?h_1
```

The branch the agent has to decide about is now a hole, and its goal says exactly what
holds there:

```json
{"id": "h_1", "type": "ℤ", "hypotheses": ["¬(b ≠ 0)"], "locals": [{"name": "a", "type": "ℤ"}, {"name": "b", "type": "ℤ"}]}
```

The agent proposes a value with `aleth fill`. The value is written only after the kernel
has re-checked the whole file with it in place. When nothing is left, the report says so:

```json
{"state": "done", "advice": "All conditions are established. Stop editing this file.", "diagnostics": [], "goals": []}
```

## Quick start

From this directory:

```
bin/aleth check examples/sign.ax         # done
bin/aleth check examples/ratio.ax        # a missing condition, with the input that breaks it
bin/aleth check examples/bucket.ax       # inputs no clause covers
bin/aleth check examples/logic.ax        # a Boolean claim that does not follow
bin/aleth calc examples/holes.ax --hole next --expect-hash HASH   # let the checker compute a value
python3 -m unittest discover -s tests    # the test suite
```

`python3 -m aleth …` works too, from this directory.

## How the loop fits together

<p align="center">
  <img src="docs/agent-loop.svg" alt="The agent loop: check, repair, fill, done, run" width="820">
</p>

<p align="center">
  <img src="docs/trust-boundary.svg" alt="Trust boundary: the kernel decides, everything else proposes" width="820">
</p>

## Notation

| You write | It means |
|---|---|
| `f : ℤ → ℤ` | `f` has this type |
| `f n ≔ e` | `f` is defined as `e` for the argument `n` |
| `f n \| n < 0 ≔ −1` | a clause with a guard. The first clause whose guard holds wins |
| `(y : ℤ \| y ≠ 0)` | a parameter that must satisfy a condition |
| `{z : ℤ \| z ≥ 0}` | an integer that satisfies a condition (a refinement type) |
| `(n : ℤ) → {z : ℤ \| z = n + 1}` | a result condition that may mention the parameters |
| `if c then a elif d then b else e` | a conditional. Its conditions are known inside their branches |
| `let x ≔ e in b` | a local binding. It is a known fact inside `b` |
| `0 < n < 10` | chains as on paper: `0 < n ∧ n < 10` |
| `?h` | a hole: not written yet |
| `decreasing n` | the parameter that shrinks at every recursive call |
| `⊤ ⊥`, `∧ ∨ ¬ → ↔`, `= ≠ < ≤ > ≥` | Booleans and comparisons |
| `+ − · / mod`, `ℤ 𝔹 𝕊` | arithmetic (unbounded integers), Boolean, text |
| `--` | a comment to the end of the line |

ASCII spellings are accepted everywhere and rewritten to the symbols by `aleth fmt`:
`:= -> /\ \/ ~ != <= >= - * and or not true false int bool text iff implies`.
`aleth fmt` changes only these spellings. Comments and layout are left as written.

Declarations are line based. An expression continues onto the next line only inside
parentheses. `;` separates two declarations on one line.

Division and remainder satisfy `a = b·(a / b) + a mod b` with `0 ≤ a mod b < |b|`.

## What `done` guarantees

For a file whose report says `done`, the kernel has established all of this:

* Every expression is well typed.
* The clauses of every function cover every input its parameters admit.
* Every call receives arguments that satisfy the callee's conditions.
* Every result satisfies the condition in the signature, using the branch conditions that hold on each path.
* Every recursive call makes a parameter strictly smaller, so every function terminates.
* Division never divides by zero.

When the kernel cannot establish one of these, it reports which condition is missing
and, wherever it can, a concrete input that breaks the program.

## Working with an agent

The checker is driven through seven commands. Each prints one JSON document.

| Command | What it does |
|---|---|
| `check FILE` | Report the state, every diagnostic, every goal, and a hash of the file |
| `goal FILE --hole H --expect-hash HASH` | One hole with everything known at its position |
| `calc FILE --hole H --expect-hash HASH [--apply]` | Try values the checker can prove; write the first one that passes |
| `fill FILE --hole H --with EXPR --expect-hash HASH [--dry-run]` | Propose an expression for a hole |
| `repair FILE --code C --at L:C --with R --expect-hash HASH` | Apply a repair a diagnostic offered |
| `run FILE FUNCTION [ARG…]` | Run a program with no errors and no holes |
| `fmt FILE [--check]` | Rewrite operator spellings to the canonical symbols |

Four rules make this safe to let an agent drive:

* **Nothing is accepted on trust.** A filled value or a repair is written only after the
  kernel has re-checked the whole file with it in place. A value of the wrong type is
  refused and the file is left alone.
* **Every edit is anchored.** The agent passes the hash from the last report it read.
  If the file changed since, the edit is refused instead of landing somewhere else.
  A negative value needs an equals sign: `--with=-1`.
* **Loop memory.** Each check is recorded in `.aleth/state.json`. Checking the very same
  text again adds an `I-UNCHANGED` diagnostic instead of printing the same errors as if
  something had changed.
* **A done signal.** `done` comes with the instruction to stop editing the file.

The exit status is that of the report printed: `0` done, `3` holes remain, `2` errors.
It is `1` when nothing was reported because the command was refused.

A typical loop:

```
check  → errors with repairs → repair → goals → calc, or fill → … → done → run
```

### Diagnostic codes

| Code | Meaning |
|---|---|
| `E-COND` | A condition is missing here. Comes with `needed`, `known`, `counterexample`, `repairs` |
| `E-RESULT` | The result does not satisfy the condition in the signature |
| `E-COVER` | Some inputs match no clause. Comes with one such input |
| `E-TERM` | A recursive call does not make any parameter smaller |
| `E-FRAGMENT` | The checker cannot decide a condition (see Limits) |
| `E-TYPE` `E-ARITY` `E-UNBOUND` `E-SIG` `E-ORDER` `E-DUP` `E-HOLE` `E-MEASURE` `E-PARSE` | Ordinary errors in the shape of the program |
| `W-UNREACH` | No input can reach this clause |
| `W-OVERLAP` | Two clauses have guards that can both hold. The earlier one wins |
| `W-REDUNDANT` | A conjunct of a guard always holds here |
| `I-UNCHANGED` | This file was already checked in exactly this form |
| `E-ANCHOR` `E-FILL` `E-REPAIR` | The command was refused. Nothing was written |
| `E-PRE` `E-RUN` `E-DEPTH` | `run` refused: an argument violates its condition, or the program is not proved |

Warnings do not prevent `done`.

## What the checker can decide

The kernel decides conditions built from Booleans and linear integer arithmetic:
addition, subtraction, multiplication by a constant, comparisons, and the Boolean
connectives. On top of that it handles two more things:

* **Quotient and remainder by a constant**, so a condition such as `n mod 2 = 0` can be used.
* **A call as a fixed unknown value.** Functions are total and have no effects, so the
  same call always denotes the same number. That lets a function's declared result
  condition be used at a call site, which is what makes the Ackermann function
  (`examples/ack.ax`) checkable.

The procedure is exact for this fragment. Outside it the kernel says
`E-FRAGMENT`. It never guesses.

## Limits

* **Undecidable here** (reported as `E-FRAGMENT`, never a wrong answer): a product of
  two varying terms, such as `n·n`; division by a varying divisor; comparing text; an
  `if` or a varying divisor inside a condition.
* **Search budget.** Very large conditions exceed the checker's search budget and are
  reported the same way.
* **Small language.** No lists, no user-defined data types, no lambdas, no input or
  output. Integers are unbounded.
* **`run` is a sanity check, not a compiler.** It interprets the program, with a
  nesting limit of 2000 calls.
* **The kernel is trusted code, not verified code.** `solve.py`, `kernel.py` and the
  parser have no proof behind them. They are tested: the decision procedure is checked
  against brute force on 800 random formulas, among other tests. A wrong answer from
  the kernel would be a bug, and the kind of bug that matters most.
* **Counterexamples are minimal only by accident.** The checker returns the first
  example it finds.

## Trust boundary

| Module | Role | If it is wrong |
|---|---|---|
| `solve.py` | Decision procedure for the condition language | A wrong program could be accepted |
| `kernel.py` | Type checker and obligation generator | A wrong program could be accepted |
| `syntax.py` | Lexer, parser, canonical printer | Programs could be misread |
| `helpers.py` | Hole filler, repairs, anchored edits, loop memory | Unhelpful, but nothing wrong gets written |
| `eval.py` | Interpreter | A wrong result from `run` |
| `cli.py` | The command-line protocol | A confusing report |

The last three never decide whether a program is correct. They only propose, and every
proposal goes back through the kernel.

## Tests

```
python3 -m unittest discover -s tests
```

| File | What it covers |
|---|---|
| `tests/test_solve.py` | The decision procedure, including 800 random formulas checked against brute force |
| `tests/test_syntax.py` | Notation, precedence, canonical printing, capture-avoiding substitution |
| `tests/test_kernel.py` | Which conditions are proved, which are reported, and with what counterexamples |
| `tests/test_cli.py` | The whole protocol on real files: repair, fill, refusal, stale hashes, loop memory |

## Layout

```
bin/aleth        launcher
aleth/           the checker (see the trust boundary above)
docs/            infographics (SVG)
examples/        small programs, several of them deliberately unfinished
tests/           the test suite
ci.sh            local CI: everything the release requires, no network
```

## Local CI and releases

Releases use date versions (`v2026.12.25`). Before tagging, run:

```
./ci.sh
```

It compiles every module, runs the whole test suite, verifies every example is in
canonical notation, checks each example's expected report state, and prints the CLI
version. It needs no network and no third-party tools; anything not green blocks the
release.

## License

[Apache License 2.0](LICENSE).

## Not built yet

A Rust port, lists and user-defined data types, lambdas, and the GPU layer for matrix
arithmetic discussed alongside this language.
