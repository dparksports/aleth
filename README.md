# Aleth (working name)

A programming language written in mathematical notation, for the parts of ML research that are
*conditions*: shapes, divisibility, positivity, bounds, termination. You write a layer or a
hyperparameter as you would on paper; a trusted kernel proves the conditions; an agent fills the
gaps you leave as holes; and a checked program emits starter Python or PyTorch.

```
attend : (T : ℤ | T > 0) → (D : ℤ | D > 0) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ)
attend T D q k v ≔ matmul (msoftmax (mscale (rsqrt (toRealPos D)) (matmul q (transpose k)))) v
```

This is "Attention Is All You Need", equation 1, and `aleth check` on it says `done`: the shapes
compose (`T×D` with `D×T` gives `T×T`), every input is covered, the scale factor is positive, and
each row of the weights sums to 1. A variant with keys of another width does **not** check — it
names the length that would have to be two things at once. No tensor was allocated; no GPU was
involved.

* Runs on Python 3.9 or newer with nothing else to install. Standard library only: no packages,
  no Homebrew, no network.
* Current version: **2026.12.25-2** (date versioning). Licensed under [Apache-2.0](LICENSE).

<p align="center">
  <img src="docs/notation.svg" alt="Aleth notation at a glance" width="860">
</p>

The name is a placeholder. Rename it freely.

## Why

Most research code is right in its NumPy/PyTorch and wrong in its conditions — the conditions the
paper states in passing or takes for granted: the width is a multiple of the head count; `d_k` is
positive so the square root is defined; the scores are non-negative so softmax is safe; the loop
terminates. These bugs are found late, on the GPU, by crash or by silently wrong numbers.

Aleth makes them the type system. Conditions live in signatures and guards; a kernel proves them
for *every* input, not a test batch; what it cannot prove it reports precisely, with the failing
arithmetic and a concrete input:

<p align="center">
  <img src="docs/conditions.svg" alt="What an Aleth report looks like" width="860">
</p>

Because the language is small and the reports are JSON, an LLM agent can drive the whole loop:
draft from the paper, apply repairs, fill holes, stop at `done`. That is the intended use.

## From a paper to a program

The division of labour: the scientist owns intent (which equation, which assumptions); the agent
owns the draft and asks precise questions; the kernel owns the verdict. An agent opening the
repository reads [AGENTS.md](AGENTS.md) and works through the `paper-to-program` skill. The full
workflow is in [docs/workflow.md](docs/workflow.md).

<p align="center">
  <img src="docs/paper-to-program.svg" alt="From a paper to a program: the scientist, the agent and the checker" width="860">
</p>

Each diagnostic asks one question: *does the paper make this condition true?* If yes, the agent
puts it in the program (a refinement, a guard); if the program is wrong, it fixes the program; if
the paper is silent, it stops and asks, quoting what is needed. Unsettled parts are written as
holes `?h`, and a hole's goal lists everything known at its position.

RMSNorm shows the loop catching something (Zhang & Sennrich, 2019, eq. 9). The agent drafts the
scale factor with a hole and tries the paper's formula without ε first:

```
$ aleth fill rmsnorm.ax --hole scale --with 'rsqrt (mean_square n x)' --expect-hash HASH
{"state": "refused", "diagnostics": [{"code": "E-FRAGMENT", "needed": "mean_square n x > 0", …}]}

$ aleth fill rmsnorm.ax --hole scale --with 'rsqrt (mean_square n x + e)' --expect-hash HASH
{"state": "done", "applied": true, "assumed": ["sum"]}
```

The mean square is non-negative, not positive — an all-zero input makes it zero, which is why the
paper adds ε. And the report says what the file assumes: `sum` redeclared with the contract that a
sum of non-negative numbers is non-negative, which the checker cannot derive and nobody should
have to guess.

## The idea in one example

```
div : (x : ℤ) → (y : ℤ | y ≠ 0) → ℤ
div x y ≔ x / y

ratio : (a : ℤ) → (b : ℤ) → ℤ
ratio a b ≔ div a b
```

`aleth check` does not say "type error". It says what is missing and names an input that breaks
the program:

```json
{
  "state": "errors",
  "diagnostics": [
    {
      "code": "E-COND",
      "message": "`b` (to be passed as argument 2 of `div`) must satisfy `b ≠ 0`, and that does not follow from what is known here.",
      "needed": "b ≠ 0",
      "known": [],
      "counterexample": {"a": 0, "b": 0},
      "repairs": [
        {"id": "r2", "kind": "split", "condition": "b ≠ 0", "new_hole": "h_1",
         "apply": "aleth repair examples/ratio.ax --code E-COND --at 8:19 --with r2 --expect-hash sha256:…"}
      ]
    }
  ],
  "goals": [],
  "hash": "sha256:…"
}
```

Running the printed `apply` command rewrites the clause into `ratio a b ≔ if b ≠ 0 then div a b
else ?h_1`. The branch the agent must decide about is now a hole whose goal says exactly what
holds there. A fill is written only after the kernel has re-checked the whole file with it in
place. When nothing is left:

```json
{"state": "done", "advice": "All conditions are established. Stop editing this file.", "diagnostics": [], "goals": []}
```

## Quick start

From this directory:

```
bin/aleth check examples/sign.ax         # done
bin/aleth check examples/ratio.ax        # a missing condition, with the input that breaks it
bin/aleth check examples/attention.ax    # Attention Is All You Need, eq. 1: done
bin/aleth check examples/rmsnorm.ax      # RMSNorm, eq. 9: done, one contract reported as assumed
bin/aleth check examples/shapes.ax       # a shape error, naming the length that cannot be two things
bin/aleth check examples/numbers.ax      # a wrong hyperparameter, with the arithmetic shown
bin/aleth check examples/positivity.ax   # two conditions that do not follow, with real inputs
bin/aleth run examples/attention.ax attend 2 2 '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨⟨1.0, 2.0⟩, ⟨3.0, 4.0⟩⟩'
bin/aleth emit examples/mlp.ax --lang torch     # starter PyTorch code
python3 -m unittest discover -s tests    # the test suite (135 tests)
```

`python3 -m aleth …` works too, from this directory.

<p align="center">
  <img src="docs/agent-loop.svg" alt="The agent loop: check, repair, fill, done, run" width="860">
</p>

## Notation

| You write | It means |
|---|---|
| `f : ℤ → ℤ` | `f` has this type |
| `f n ≔ e` | `f` is defined as `e` for the argument `n` |
| `f n \| n < 0 ≔ −1` | a clause with a guard. The first clause whose guard holds wins |
| `(y : ℤ \| y ≠ 0)` | a parameter that must satisfy a condition |
| `{z : ℤ \| z ≥ 0}` | a value that satisfies a condition (a refinement type) |
| `(n : ℤ) → {z : ℤ \| z = n + 1}` | a result condition that may mention the parameters |
| `ℝ`, `0.5` | real numbers. An integer literal stands where a real is expected (`x > 0`); a variable needs `toReal` |
| `Vec n τ` | a sequence of `n` elements of type `τ`. A vector is `Vec n ℝ`, a matrix `Vec m (Vec n ℝ)` |
| `⟨1.0, 2.0⟩`, `v[i]`, `#v` | a sequence literal, element `i` (from 0), the length |
| `Vec m {r : ℝ \| r > 0}` | a sequence whose every element satisfies a condition |
| `map f v`, `zipWith f u v` | element by element, `f` a named function |
| `fold f e v`, `tabulate n f`, `slice v lo hi`, `concat u v` | a running fold, a sequence built from indices, a range, two sequences joined |
| `prim f : τ` | a primitive: a contract the checker takes as given and a backend implements |
| `if c then a elif d then b else e` | a conditional. Its conditions are known inside their branches |
| `let x ≔ e in b` | a local binding. It is a known fact inside `b` |
| `0 < n < 10` | chains as on paper: `0 < n ∧ n < 10` |
| `?h` | a hole: not written yet |
| `decreasing n` | the parameter that shrinks at every recursive call (a sequence: gets shorter) |
| `⊤ ⊥`, `∧ ∨ ¬ → ↔`, `= ≠ < ≤ > ≥` | Booleans and comparisons. `∧` and `∨` stop early |
| `+ − · / mod`, `ℤ ℝ 𝔹 𝕊` | arithmetic (integers unbounded), Boolean, text |
| `--` | a comment to the end of the line |

ASCII spellings are accepted everywhere and rewritten to the symbols by `aleth fmt`
(`:= -> /\ \/ ~ != <= >= - * and or not true false int bool text real iff implies`). Declarations
are line based; an expression continues onto the next line only inside parentheses; `;` separates
two declarations on one line. Integer division satisfies `a = b·(a / b) + a mod b` with
`0 ≤ a mod b < |b|`.

### The standard prelude

Dimensions are inferred from the arguments and never written: `softmax v`, `matmul q k`. A
definition in the file with the same name replaces a prelude primitive.

| Primitive | Contract |
|---|---|
| `abs` | `ℝ → {r : ℝ \| r ≥ 0}` |
| `exp` | `ℝ → {r : ℝ \| r > 0}` |
| `log` | `(x : ℝ \| x > 0) → ℝ` |
| `sqrt` | `(x : ℝ \| x ≥ 0) → {r : ℝ \| r ≥ 0}` |
| `rsqrt` | `(x : ℝ \| x > 0) → {r : ℝ \| r > 0}` |
| `sigmoid` | `ℝ → {r : ℝ \| r > 0 ∧ r < 1}` |
| `tanh` | `ℝ → {r : ℝ \| r > −1 ∧ r < 1}` |
| `relu` | `ℝ → {r : ℝ \| r ≥ 0}` |
| `toReal` | `ℤ → ℝ` |
| `toRealPos` | `(x : ℤ \| x > 0) → {r : ℝ \| r > 0}` |
| `round` | `ℝ → ℤ` |
| `sum` | `Vec n ℝ → ℝ` |
| `min`, `max` | `Vec n ℝ → ℝ`, with `n > 0` |
| `dot` | `Vec n ℝ → Vec n ℝ → ℝ` |
| `norm` | `Vec n ℝ → {r : ℝ \| r ≥ 0}`, with `n > 0` |
| `vscale` | `ℝ → Vec n ℝ → Vec n ℝ` |
| `vadd` | `Vec n ℝ → Vec n ℝ → Vec n ℝ` |
| `matmul` | `Vec m (Vec k ℝ) → Vec k (Vec n ℝ) → Vec m (Vec n ℝ)` |
| `mvmul` | `Vec m (Vec n ℝ) → Vec n ℝ → Vec m ℝ` |
| `madd` | `Vec m (Vec n ℝ) → Vec m (Vec n ℝ) → Vec m (Vec n ℝ)` |
| `mscale` | `ℝ → Vec m (Vec n ℝ) → Vec m (Vec n ℝ)` |
| `transpose` | `Vec m (Vec n ℝ) → Vec n (Vec m ℝ)` |
| `softmax` | `Vec n ℝ → {z : Vec n ℝ \| min z ≥ 0 ∧ sum z = 1}`, with `n > 0` |
| `msoftmax` | `Vec m (Vec n ℝ) → Vec m {r : Vec n ℝ \| min r ≥ 0 ∧ sum r = 1}`, with `n > 0` |

## What `done` guarantees

For a file whose report says `done`, the kernel has established — for every input satisfying the
signature, taking each primitive's contract as given:

* every expression is well typed;
* the clauses of every function cover every input its parameters admit;
* every call receives arguments that satisfy the callee's conditions;
* every result satisfies the condition in the signature, using the branch conditions that hold on each path;
* every sequence has the length its type states, and every index is in range;
* every recursive call makes a parameter strictly smaller (a sequence: shorter), so every function terminates;
* division never divides by zero.

A primitive declared with `prim` in the file is a contract the file adds; the report lists those
under `assumed`.

### What `done` does **not** mean

* **Not that the program is faithful to the paper.** The checker cannot read. It would accept the
  wrong scale factor if it had the right type. Faithfulness is the scientist's review, plus `run`
  on inputs with a hand-computed answer, plus comparison against a reference implementation.
* **Not exact floating point.** The checker proves the program over the real numbers; the backends
  compute in float64. `W-FLOAT` points at a closed comparison where the two already disagree
  (`0.1 + 0.2 = 0.3`).
* **Not that the primitives are implemented correctly.** Their contracts are trusted; the
  interpreter runs the same functions the Python backend emits, and tests compare the two.
* **Nothing about training, speed, memory, or a GPU.** Those are outside the language.

## Working with an agent

Eight commands, one JSON document each:

| Command | What it does |
|---|---|
| `check FILE` | Report the state, every diagnostic, every goal, and a hash of the file |
| `goal FILE --hole H --expect-hash HASH` | One hole with everything known at its position |
| `calc FILE --hole H --expect-hash HASH [--apply]` | Try values the checker can prove; write the first one that passes |
| `fill FILE --hole H --with EXPR --expect-hash HASH [--dry-run]` | Propose an expression for a hole |
| `repair FILE --code C --at L:C --with R --expect-hash HASH` | Apply a repair a diagnostic offered |
| `run FILE FUNCTION [ARG…]` | Run a program with no errors and no holes |
| `emit FILE [--lang python\|torch] [--output PATH]` | Code for a program that says `done` |
| `fmt FILE [--check]` | Rewrite operator spellings to the canonical symbols |

<p align="center">
  <img src="docs/trust-boundary.svg" alt="Trust boundary: the kernel decides, everything else proposes" width="860">
</p>

Four rules make this safe to let an agent drive:

* **Nothing is accepted on trust.** A filled value or a repair is written only after the kernel has
  re-checked the whole file with it in place. A value of the wrong type is refused and the file is
  left alone.
* **Every edit is anchored.** The agent passes the hash from the last report it read; if the file
  changed since, the edit is refused instead of landing somewhere else. A negative value needs an
  equals sign: `--with=-1`.
* **Loop memory.** Each check is recorded in `.aleth/state.json`; checking the very same text again
  adds `I-UNCHANGED` instead of repeating the errors as if they were news.
* **A done signal.** `done` comes with the instruction to stop editing the file.

The exit status is that of the report printed: `0` done, `3` holes remain, `2` errors; `1` when the
command was refused. Arguments of `run` are written in Aleth's notation (`7`, `0.5`, `−1`, `⊤`,
`"text"`, `⟨1.0, 2.0⟩`); a negative number written with the ASCII `-` needs `--` in front of the
arguments.

A typical loop: `check → errors with repairs → repair → goals → calc, or fill → … → done → run, emit`.

### Diagnostic codes

| Code | Meaning |
|---|---|
| `E-COND` | A condition is missing here. Comes with `needed`, `known`, `counterexample`, `walkthrough`, `repairs` |
| `E-RESULT` | The result does not satisfy the condition in the signature, or the sequence its length |
| `E-COVER` | Some inputs match no clause. Comes with one such input |
| `E-TERM` | A recursive call does not make any parameter smaller |
| `E-FRAGMENT` | The checker cannot decide a condition. It is not saying the program is wrong |
| `E-TYPE` `E-ARITY` `E-UNBOUND` `E-SIG` `E-ORDER` `E-DUP` `E-HOLE` `E-MEASURE` `E-PARSE` | Ordinary errors in the shape of the program |
| `W-UNREACH` | No input can reach this clause |
| `W-OVERLAP` | Two clauses have guards that can both hold. The earlier one wins |
| `W-REDUNDANT` | A conjunct of a guard always holds here |
| `W-FLOAT` | A comparison holds for the reals and not in float64, which the backends use |
| `I-UNCHANGED` | This file was already checked in exactly this form |
| `E-ANCHOR` `E-FILL` `E-REPAIR` | The command was refused. Nothing was written |
| `E-PRE` `E-RUN` `E-DEPTH` | `run` refused: an argument violates its condition, or the program is not proved |
| `E-EMIT` | `emit` refused: the program uses a primitive this backend does not implement |

Warnings do not prevent `done`.

## What the checker can decide

Three layers, each used where the one before does not reach:

* **Linear integer arithmetic, exactly**: addition, subtraction, multiplication by a constant,
  comparisons, the Boolean connectives, quotient and remainder by a constant (`n mod 2 = 0`). A
  call with an integer result is a fixed unknown value, which lets a declared result condition be
  used at a call site (`examples/ack.ax`).
* **Closed terms, by exact value**: `384 mod 7`, `0.1 + 0.2`. This is what `walkthrough` computes
  with.
* **The sign of a term that is neither.** A real number nothing else is known about is positive,
  negative or zero. The kernel collects the signs the hypotheses state, closes them under what an
  ordered field guarantees (`w > 0 ∧ x > 0` gives `w·x > 0`; a quotient by a positive constant
  keeps its sign; sums are brought to one form, so `(x + e) − x` is seen to be `e`), and splits on
  the sign of up to four unsettled terms. `x·x ≥ 0` is proved this way, and so is
  `n·m + 1 > 0` from `n > 0 ∧ m > 0`.

Outside these it says `E-FRAGMENT`. It never guesses. Counterexamples drawn from the sign layer are
reported only after exact evaluation has confirmed they really break the condition.

A primitive's dimensions are inferred from the shapes of its arguments: in `matmul q (transpose k)`
the inner length is read off `q` and checked against `k`. When two arguments give a dimension two
values, the report names them.

## Code generation

`aleth emit` translates a program that says `done`, literally: one Python function per definition,
clauses as branches in order, each expression as written. It is a starting point for the research
engineer, not tuned code.

| Backend | Sequences and primitives | How it is checked |
|---|---|---|
| `python` | Lists; the prelude as small functions | Compared with the interpreter, result for result (`tests/test_emit.py`, `ci.sh`) |
| `torch` | Tensors; `torch.exp`, `a @ b`, `torch.softmax(v, dim=-1)`, … | Checked to be valid Python with every name defined. **Not executed: PyTorch is not installed here** |

In the PyTorch backend, pass tensors: the functions take `T`, `D`, … as plain integers and the
sequences as tensors (`torch.float32` for a literal). The forms stay loops in Python.

## Limits

* **Real numbers are the real numbers** — see "What `done` does not mean" above.
* **Undecidable here** (`E-FRAGMENT`, never a wrong answer): algebra. The checker does not know
  that `x·y` is `y·x`, and it cannot relate two different sums of the same terms beyond their
  signs. Neither can it derive that `min v > 0` says something about each element of `v` (write
  `Vec n {r : ℝ | r > 0}` instead, which does), nor that a sum of non-negative numbers is
  non-negative (`examples/rmsnorm.ax` declares that as a contract). Division by a varying divisor;
  text; an `if` inside a condition are also outside.
* **No loops, no lambdas, no randomness, no input or output, no differentiation.** The sequence
  forms and recursion over a sequence's length are what there is. A paper that needs the rest is
  written around them.
* **Search budget.** Very large conditions exceed the checker's budget and are reported the same way.
* **Counterexamples are chosen, not minimised.** For a condition on the elements of a sequence, the
  report offers one element (say `j = 0`) with a value that fails; any element would do.
* **`run` is a sanity check, not a compiler.** It interprets the program, with a nesting limit of
  2000 calls.
* **The kernel is trusted code, not verified code.** `solve.py`, `kernel.py` and the parser have no
  proof behind them. They are tested: the decision procedure against brute force on 800 random
  formulas, the sign layer against exact evaluation on random programs, the Python backend against
  the interpreter, the rest by example. A wrong answer from the kernel would be a bug, and the kind
  of bug that matters most.

## Tests

```
python3 -m unittest discover -s tests
```

| File | What it covers |
|---|---|
| `tests/test_solve.py` | The decision procedure, including 800 random formulas checked against brute force |
| `tests/test_signs.py` | The sign layer, on random programs checked against exact evaluation |
| `tests/test_syntax.py` | Notation, precedence, canonical printing, capture-avoiding substitution |
| `tests/test_kernel.py` | Which conditions are proved, which are reported, and with what counterexamples |
| `tests/test_emit.py` | The Python backend against the interpreter; the PyTorch backend's shape; the `emit` command |
| `tests/test_cli.py` | The whole protocol on real files: repair, fill, refusal, stale hashes, loop memory |

## Layout

```
AGENTS.md          what an agent reads first: the rules, the trust boundary, how to report
bin/aleth          launcher
aleth/             the checker (see the trust boundary above)
docs/              workflow.md and the infographics (SVG)
examples/          small programs, several of them deliberately unfinished
tests/             the test suite
.agents/skills/    the paper-to-program skill
ci.sh              local CI: everything the release requires, no network
```

## Local CI and releases

Releases use date versions (`v2026.12.25`, `v2026.12.25-2` for a same-day follow-up). Before
tagging, run `./ci.sh`. It compiles every module, runs the whole test suite, verifies every example
is in canonical notation, checks each example's expected report state, emits every finished program
for both backends, confirms that the emitted Python gives the same answers as the interpreter, and
prints the CLI version. No network, no third-party tools; anything not green blocks the release.

## License

[Apache License 2.0](LICENSE).

## Not built yet

A Rust port, user-defined data types, lambdas, loops, randomness and input/output, differentiation
and optimizers, execution on a GPU, and a PyTorch backend that has been run.
