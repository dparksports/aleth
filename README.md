# Aleth  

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

<div align="center">

![Aleth notation at a glance](https://cdn.jsdelivr.net/gh/dparksports/aleth@main/docs/notation.png)

</div>

The name is a placeholder. Rename it freely.

## Why

Most research code is right in its NumPy/PyTorch and wrong in its conditions — the conditions the
paper states in passing or takes for granted: the width is a multiple of the head count; `d_k` is
positive so the square root is defined; the scores are non-negative so softmax is safe; the loop
terminates. These bugs are found late, on the GPU, by crash or by silently wrong numbers.

Aleth makes them the type system. Conditions live in signatures and guards; a kernel proves them
for *every* input, not a test batch; what it cannot prove it reports precisely, with the failing
arithmetic and a concrete input:

<div align="center">

![What an Aleth report looks like](https://cdn.jsdelivr.net/gh/dparksports/aleth@main/docs/conditions.png)

</div>

Because the language is small and the reports are JSON, an LLM agent can drive the whole loop:
draft from the paper, apply repairs, fill holes, stop at `done`. That is the intended use.

## From a paper to a program

The division of labour: the scientist owns intent (which equation, which assumptions); the agent
owns the draft and asks precise questions; the kernel owns the verdict. An agent opening the
repository reads [AGENTS.md](AGENTS.md) and works through the `paper-to-program` skill. The full
workflow is in [docs/workflow.md](docs/workflow.md).

<div align="center">

![From a paper to a program: the scientist, the agent and the checker](https://cdn.jsdelivr.net/gh/dparksports/aleth@main/docs/paper-to-program.png)

</div>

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
bin/aleth show examples/gradient.ax --format md # every definition as an equation, with what it needs and trusts
bin/aleth test examples/attention.ax attend     # do the implementations compute the checked equations
bin/aleth gate examples/gradient.ax --set rate=0.3     # refused: 0.3·4.0 = 1.2, and 1.2 < 1.0 is false
bin/aleth experiment experiments/linear-regression.json  # gated, tested, run for three seeds, judged by its task
python3 -m unittest discover -s tests    # the test suite (242 tests)
```

`python3 -m aleth …` works too, from this directory. Every command answers with one JSON document:
`show` puts the document under `text` and `emit` the code under `code`, unless `--output PATH`
sends it to a file.

<div align="center">

![The agent loop: check, repair, fill, done, run](https://cdn.jsdelivr.net/gh/dparksports/aleth@main/docs/agent-loop.png)

</div>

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
definition in the file with the same name replaces a prelude primitive. The same contracts, with
what each needs and gives, are generated into [`docs/reference.md`](docs/reference.md).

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
  on inputs with a hand-computed answer, plus `aleth test --impl` against the reference
  implementation the program was transcribed from.
* **Not exact floating point.** The checker proves the program over the real numbers; the backends
  compute in float64. `W-FLOAT` points at a closed comparison where the two already disagree
  (`0.1 + 0.2 = 0.3`). `aleth test` finds where it matters on inputs: `exp` has the contract
  `r > 0`, and in float64 `exp(−800)` is exactly `0.0`.
* **Not that the primitives are implemented correctly.** Their contracts are trusted; the
  interpreter runs the same functions the Python backend emits, and tests compare the two.
* **Nothing about training, speed, memory, or a GPU.** Those are outside the language. An
  experiment can be gated, run on record and judged (below), not proved.

## Working with an agent

Twelve commands, one JSON document each:

| Command | What it does |
|---|---|
| `check FILE` | Report the state, every diagnostic, every goal, and a hash of the file |
| `goal FILE --hole H --expect-hash HASH` | One hole with everything known at its position |
| `calc FILE --hole H --expect-hash HASH [--apply]` | Try values the checker can prove; write the first one that passes |
| `fill FILE --hole H --with EXPR --expect-hash HASH [--dry-run]` | Propose an expression for a hole |
| `repair FILE --code C --at L:C --with R --expect-hash HASH` | Apply a repair a diagnostic offered |
| `run FILE FUNCTION [ARG…]` | Run a program with no errors and no holes |
| `show FILE… [--format json\|md\|latex] [--prelude] [--output PATH] [--check]` | Every definition as an equation, with what it needs, gives and trusts |
| `emit FILE [--lang python\|torch] [--output PATH] [--checked]` | Code for a program that says `done`; with `--checked`, code that asserts its own conditions |
| `test FILE FUNCTION [--cases N] [--input JSON] [--impl PATH[:NAME]]` | Do the implementations compute the checked equations, on inputs the proof allows |
| `gate FILE [--set NAME=VALUE]… [--config EXPERIMENT]` | Is a configuration allowed by the conditions the program states |
| `experiment EXPERIMENT [--runs DIR] [--dry-run]` | Gate, test, run each seed on record, read the result against the task's criterion |
| `fmt FILE [--check]` | Rewrite operator spellings to the canonical symbols |

<div align="center">

![Trust boundary: the kernel decides, everything else proposes](https://cdn.jsdelivr.net/gh/dparksports/aleth@main/docs/trust-boundary.png)

</div>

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

A typical loop: `check → errors with repairs → repair → goals → calc, or fill → … → done → show → test →
emit`. For an experiment it goes on: `gate → experiment → result`.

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
| `W-FLOAT` | A comparison holds for the reals and not in float64, which the backends use. From `test`: a result condition that failed in float64 or in emulated float32, with the input |
| `W-RUN` | `test`: an input the signature allows took too long, or the interpreter could not run it. It was skipped |
| `I-UNCHANGED` | This file was already checked in exactly this form |
| `E-ANCHOR` `E-FILL` `E-REPAIR` | The command was refused. Nothing was written |
| `E-PRE` `E-RUN` `E-DEPTH` | `run` refused: an argument violates its condition, or the program is not proved |
| `E-EMIT` | `emit`, `test` or `experiment` refused: the program uses a primitive this backend does not implement, such as a contract the file declared with `prim` |
| `E-SAMPLE` `E-INPUT` `E-IMPL` | `test` refused: no admissible input could be drawn, a pinned input is not admissible, or the implementation is not there |
| `E-CONFIG` `E-GATE` `E-TEST` | `gate` or `experiment` refused: the experiment file is incomplete, the kernel refuses the configuration, or an implementation disagreed before anything ran |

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

Every generated function carries its equation: the definition as written, the line it comes from,
and what it needs, gives and trusts, as its docstring. With `--checked` it also asserts those
conditions where they apply, on entry and on return:

```python
def attend(T, D, q, k, v):
    """attend T D q k v ≔ matmul (msoftmax (mscale (rsqrt (toRealPos D)) (matmul q (transpose k)))) v

    examples/attention.ax:4
    needs: T > 0, D > 0
    gives: Vec T (Vec D ℝ)
    trusts: matmul, mscale, msoftmax, rsqrt, toRealPos, transpose
    """
    assert _holds(lambda _x: (_x > 0), T, 0), '`attend`: argument `T` must satisfy T > 0'
    assert _conforms(q, (T, D)), '`attend`: argument `q` must be of type Vec T (Vec D ℝ)'
    # … one line for each parameter
    _r = _matmul(_msoftmax(_mscale(_rsqrt(_float(D)), _matmul(q, _transpose(k)))), v)
    assert _conforms(_r, (T, D)), 'the result of `attend` must be of type Vec T (Vec D ℝ)'
    return _r
```

The assertions are exact, as the conditions are. One that holds only over the real numbers
(`sum r = 1`) fails where float arithmetic does, and says so.

## Writing the equations out

A checked `.ax` file is one source, and `aleth show` writes it out again as what a reader wants:
each definition as an equation, with the conditions it needs, what it gives, and the primitives it
takes on trust through every definition it calls. JSON for an agent, Markdown to read
(`--format md`), LaTeX for a paper (`--format latex`, core LaTeX only). With `--output PATH` the
document itself is written to the file; without it, it is under `text` in the report. The card for
`step` in `examples/gradient.ax`:

```json
{"name": "step", "kind": "function",
 "parameters": [{"name": "n", "type": "ℤ", "condition": "n > 0"}, {"name": "a", "type": "ℝ", "condition": "a > 0"},
                {"name": "w", "type": "Vec n ℝ", "condition": null}, {"name": "x", "type": "Vec n ℝ", "condition": null},
                {"name": "t", "type": "ℝ", "condition": null}],
 "needs": ["n > 0", "a > 0"],
 "gives": {"name": null, "type": "Vec n ℝ", "condition": null},
 "equations": [{"text": "step n a w x t ≔ vadd w (vscale (−2.0·a·(dot w x − t)) x)", "at": {"line": 11, "col": 1, "end_line": 11, "end_col": 58}}],
 "calls": [], "trusts": ["dot", "vadd", "vscale"], "assumed": []}
```

The `needs` and `trusts` lines are what neither a paper nor a code file states. A contract the file
declares itself is listed under `assumed`, not `trusts`. A program with holes or errors is written
out too, with what is not established. [`docs/reference.md`](docs/reference.md) is generated this
way from the prelude and every example; `ci.sh` fails when it is out of date.

## Testing an implementation

`aleth test` draws inputs at random, checks each against the signature before using it, and
compares what the implementations compute on it:

| Candidate | What it is | How it is compared |
|---|---|---|
| `python` | the code `aleth emit` writes | has to agree exactly: it runs the interpreter's own runtime |
| `python-checked` | the same with `--checked` | the conditions are asserted on every input and on every result |
| `torch` | the PyTorch backend | run where PyTorch is installed; `skipped` where it is not |
| `impl` | `--impl PATH[:NAME]`: an implementation of your own | within `--rtol` and `--atol` |
| `float32` | the program in emulated single precision, every operation rounded | a probe of the arithmetic, not a backend |

A disagreement comes with the input that breaks it, written in Aleth's notation, ready for
`aleth run`. An attention with the scaling left out (`def attend(T, D, q, k, v): return v`) gives
`state: errors`, `impl: disagree`, and:

```
"counterexample": {"candidate": "impl", "command": "aleth run examples/attention.ax attend -- 2 5 '⟨⟨1.5826…⟩, ⟨…⟩⟩' …",
                   "arguments": [2, 5, [[1.582647713859684, 1e-06, …], …]], "reference": …, "value": …}
```

The probe is where "proved over the real numbers" meets the machine. `exp` has the contract
`r > 0`, and the checker relies on it. `aleth test f.ax f --input '[-800.0]'` on
`f : ℝ → {r : ℝ | r > 0}` with `f x ≔ exp x` reports, with the input:

```
W-FLOAT  the result condition of `f` did not hold in float64 on 1 of 1 inputs.
W-FLOAT  proved over the real numbers, and false in float32: the result of `f` did not satisfy its type on 1 of 1 inputs.
```

That works in both directions. From a paper: `check`, `show`, `emit`, `test`. From code: an agent
transcribes the implementation into `.ax` (the `paper-to-program` skill works the same way), `aleth
test --impl original.py` checks the transcription against the original on random admissible
inputs, and `aleth show` writes the equations out.

No input is given more than `--seconds-per-case` (default 5), and no more are drawn after
`--seconds` (default 120): a recursive program can run for longer than anyone wants to wait.
`--input` (a JSON list of arguments, repeatable) tests an input you care about first.

## Experiments on record

The rule around an experiment is the rule around a program: gates decide, an agent proposes.

| Gate | Question | Decided by |
|---|---|---|
| `check` | Is the program `done`? | The kernel |
| `gate` | Do the configuration's constants satisfy the conditions the program states? | The kernel, on a copy with them substituted |
| `test` | Do the implementations compute the checked equations? | `aleth test`, on 20 inputs |
| `run` | Was each seed run by the command, under its budget? | A manifest for each seed |
| `result` | Do the records meet the criterion? | The criterion in the task file, read before anything runs |

`examples/gradient.ax` is least squares fitted by gradient descent. Its learning rate is a
constant with the condition a step needs to converge: `rate : {a : ℝ | a > 0 ∧ a·4.0 < 1.0}`.
`aleth gate examples/gradient.ax --set rate=0.3` is refused by the kernel, with the arithmetic:

```
E-RESULT  `0.3` must satisfy `0.3 > 0 ∧ 0.3·4.0 < 1.0`, and that does not follow from what is known here.
          walkthrough: 0.3·4.0 = 1.2      0.3·4.0 < 1.0 = false
```

`tasks/linear-regression.json` states the goal and the criterion (`heldout_mse` at most 1e-6 on
three seeds); `experiments/linear-regression.json` states what to run. `aleth experiment
experiments/linear-regression.json` passes the gates, runs the three seeds in about a fifth of a
second in total, and writes `report.md`:

```
**Result: pass.** 3 of 3 seeds met the criterion (`heldout_mse` at most 1e-06).

| seed | status | seconds | heldout_mse | meets |
|---|---|---|---|---|
| 1 | ran | 0.04 | 1.93004e-19 | yes |
| 2 | ran | 0.04 | 4.15234e-23 | yes |
| 3 | ran | 0.04 | 2.40182e-22 | yes |
```

A run record (`--runs`, default `.aleth/runs/`) is written once and never rewritten: `program.ax`
(the program with the configuration's constants in it), `model.py`, `test.json`, `experiment.json`
(hashes of the program, the model, the task, the script and the three kernel files), then for each
seed its log, its `metrics.jsonl` and a `manifest.json`, and at the end `result.json` and
`report.md`. Each number in the report is the last value written for the metric in that seed's
`metrics.jsonl`. Whatever a command did — failed, hung past its budget, wrote something that is not
metrics — is recorded as it happened. The command is run without a shell: it is split before the
placeholders are filled in, so a path with a space in it stays one argument. A kernel file that
changes while a run is on makes the run `void`. A criterion that asks for more seeds than the
experiment has is refused before anything is run.

This does not prove that a network trains or generalizes. It makes a claim checkable: the
criterion is fixed before the run, and nothing is graded by the agent that made it.
`experiments/torch_train.py` is the training template for the PyTorch backend; it is valid Python,
and nothing more has been established about it, because PyTorch is not installed here.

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
| `tests/test_emit.py` | The Python backend against the interpreter; the PyTorch backend's shape; docstrings and the `--checked` build; the `emit` command |
| `tests/test_show.py` | The equation sheet: needs, trusts and assumptions read from the program; LaTeX that keeps every name and number and uses core LaTeX only |
| `tests/test_difftest.py` | Emulated float32 against IEEE single precision, operation by operation; sampled inputs that are admissible; a wrong implementation caught with an input that runs again; a proved condition shown failing in float arithmetic; a program no backend can translate, refused |
| `tests/test_experiment.py` | The gate's arithmetic; an experiment that is refused runs nothing, whether the kernel refuses its configuration, its criterion asks for more seeds than it has, or no backend can translate its program; the run record, with a path that has a space in it; the criterion fixed by the task; what is recorded when a command fails, hangs or lies; a kernel change voiding a run |
| `tests/test_cli.py` | The whole protocol on real files: repair, fill, refusal, stale hashes, loop memory |

## Layout

```
AGENTS.md          what an agent reads first: the rules, the trust boundary, how to report
bin/aleth          launcher
aleth/             the checker (see the trust boundary above)
docs/              workflow.md, reference.md (generated), and the infographics (SVG)
examples/          small programs, several of them deliberately unfinished
tasks/             a goal and a criterion for each experiment, fixed before any run
experiments/       what an experiment runs: its configuration, its run script, the PyTorch template
tests/             the test suite
.agents/skills/    the paper-to-program and run-an-experiment skills
ci.sh              local CI: everything the release requires, no network
```

## Local CI and releases

Releases use date versions (`v2026.12.25`, `v2026.12.25-2` for a same-day follow-up). Before
tagging, run `./ci.sh`. It compiles every module, runs the whole test suite, verifies every example
is in canonical notation, checks each example's expected report state, emits every finished program
for both backends, confirms that the emitted Python gives the same answers as the interpreter,
fails if the generated reference is out of date, runs the differential test on every finished
example (and checks that a wrong implementation is caught), takes the example experiment through
its gates and expects it to pass while a one-epoch variant fails, and prints the CLI version. No
network, no third-party tools; anything not green blocks the release.

## License

[Apache License 2.0](LICENSE).

---

<div align="center">

<p><a href="https://github.com/dparksports/aleth"><img src="https://cdn.jsdelivr.net/gh/dparksports/aleth@main/docs/notation.svg" alt="Aleth notation" height="36" align="center"></a> <b>Aleth</b> — a language written in mathematical notation, for the conditions ML research takes for granted.</p>

<p>
  <a href="#quick-start">Quick start</a> ·
  <a href="#notation">Notation</a> ·
  <a href="#from-a-paper-to-a-program">Paper → program</a> ·
  <a href="#working-with-an-agent">Agents</a> ·
  <a href="docs/reference.md">Prelude reference</a> ·
  <a href="docs/workflow.md">Workflow</a> ·
  <a href="AGENTS.md">AGENTS.md</a>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9%2B-306998?logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-D22128" alt="Apache-2.0"></a>
  <a href="#local-ci-and-releases"><img src="https://img.shields.io/badge/CI-ci.sh%20%28local%2C%20no%20network%29-2ea44f" alt="ci.sh: local CI, no network"></a>
  <a href="https://github.com/dparksports/aleth/tags"><img src="https://img.shields.io/badge/release-v2026.12.26-8250df" alt="Release v2026.12.26"></a>
</p>

<p>Made with the Aleth agent loop: <code>check → repair → fill → done → run</code></p>

<p><b>Research &amp; development project.</b> Aleth is an experiment, not a product: a language and a
checker for studying how agents and people can verify the same mathematics. It is shared as-is
under the <a href="LICENSE">Apache License 2.0</a>, with no promise of stability, and claims nothing
beyond what its diagnostics show.</p>

<p>Copyright © 2026 Dan Park (<a href="mailto:dpark@magicpoint.ai">dpark@magicpoint.ai</a>) · Made with ❤️ in California</p>

</div>

## Not built yet

A Rust port, user-defined data types, lambdas, loops, randomness and input/output, differentiation
and optimizers, execution on a GPU, a PyTorch backend that has been run, and a PyTorch training
template that has been run. The harness records and judges experiments; it does not run agents, and
it does not score them.

---

Copyright © 2026 Dan Park.
Released under the [Apache License 2.0](LICENSE).
Made with ❤️ in California.
