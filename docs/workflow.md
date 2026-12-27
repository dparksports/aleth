# Scientists and agents, working together

Aleth is built for three parties. Each owns one thing, and none can do another's job.

| Party | Owns | Cannot |
|---|---|---|
| The scientist or research engineer | The intent: which equation, which architecture, which conditions are genuinely assumed | Check every shape and condition by hand |
| The agent | The draft: turning the paper into a program, driving the checker, asking precise questions | Declare the program right |
| The checker (the kernel) | The verdict: which conditions are established, which are missing, and an input that breaks the program | Know what the paper means |

The value of the arrangement is that `done` means something. An agent may propose anything; nothing
is written into a program until the kernel has re-checked the whole file with it in place.

## From a paper to a program

### 1. Write down what the paper says

The agent restates the piece being implemented in the paper's own terms, as a comment with the
equation number, and lists the conditions the paper states in passing or takes for granted: a width
that is a multiple of the number of heads, a non-empty sequence, a positive scale. Conditions are
where implementations go wrong quietly, and they are what this checker is for.

### 2. Write the signature first, then the body

The signature carries the intent: shapes as `Vec` types, conditions as refinements.
`examples/numbers.ax` shows a hyperparameter that does not meet its condition; this is the report:

```json
{"code": "E-RESULT",
 "message": "`7` must satisfy `7 > 0 ∧ d_model mod 7 = 0`, and that does not follow from what is known here.",
 "needed": "7 > 0 ∧ d_model mod 7 = 0",
 "walkthrough": [{"expr": "d_model mod 7", "value": 6}, {"expr": "d_model mod 7 = 0", "value": false}]}
```

Anything not settled yet is a hole, `?name`.

### 3. Check, and answer one question per diagnostic

`bin/aleth check FILE` gives a report with a state (`errors`, `goals` or `done`), diagnostics and
goals. Each diagnostic asks the same question: *does the paper make this condition true?*

| The paper | The agent |
|---|---|
| Says so | Puts it in the program: a parameter's refinement, a guard, or the expression that has it |
| Contradicts the program | Fixes the program |
| Is silent | Stops and asks the scientist, quoting `needed` and `counterexample` |

### 4. Fill the holes

Each hole is a goal that lists everything known at its position. The agent proposes an expression
with `aleth fill`; the kernel re-checks the file and writes the proposal only if it holds.

### 5. Stop editing at `done`, then show, test, run and emit

`done` comes with the instruction to stop editing. It is also where the rest of the work starts:

```
bin/aleth show FILE --format md --output FILE.md   # every definition as an equation, to compare with the paper
bin/aleth test FILE FUNCTION                       # do the implementations compute the checked equations
bin/aleth run FILE FUNCTION ARGS…                  # the smallest input whose answer is known
bin/aleth emit FILE --lang python --checked        # starter code that names its equation and asserts its contract
```

`show` is for the scientist's review. Each definition is written out as an equation, beside the
conditions it needs, what it gives, and the primitives it takes on trust through everything it
calls: the three things neither a paper nor a code file states in one place. `docs/reference.md`
is this sheet for the prelude and every example. A card that is not the paper's equation means the
program or the reading of the paper is wrong, and which of the two is the next question for the
scientist.

## A worked example: attention, equation 1

Vaswani et al., *Attention Is All You Need* (2017), equation 1:
`Attention(Q, K, V) = softmax(QKᵀ / √d_k) V`.

The scientist asks for it with a hole where the scale factor goes, because the draft is not sure of
the notation yet:

```
attend : (T : ℤ | T > 0) → (D : ℤ | D > 0) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ)
attend T D q k v ≔ matmul (msoftmax (mscale ?scale (matmul q (transpose k)))) v
```

```
$ aleth check attend.ax
{"state": "goals", "diagnostics": [], "goals": [{"id": "scale", "type": "ℝ",
  "hypotheses": ["T > 0", "D > 0"], "locals": [{"name": "T", "type": "{T : ℤ | T > 0"}, …]}]}
```

The agent tries two fills. The first has the wrong sort; the second has the right sort but a missing
condition. Both are refused, and the file is left alone:

```
$ aleth fill attend.ax --hole scale --with 'rsqrt D' --expect-hash HASH
{"state": "refused", "applied": false, "diagnostics": [{"code": "E-TYPE",
  "message": "expected {x : ℝ | x > 0}, found {D : ℤ | D > 0} (to be passed as argument 1 of `rsqrt`)"}]}

$ aleth fill attend.ax --hole scale --with 'log (toReal D)' --expect-hash HASH
{"state": "refused", "applied": false, "diagnostics": [{"code": "E-FRAGMENT", "needed": "toReal D > 0",
  "message": "`toReal D` (to be passed as argument 1 of `log`) must satisfy `toReal D > 0`, …"}]}
```

The second refusal is informative: `toReal` promises nothing about the sign, `toRealPos` does. The
paper's scale factor is accepted:

```
$ aleth fill attend.ax --hole scale --with 'rsqrt (toRealPos D)' --expect-hash HASH
{"state": "done", "applied": true, "written": true, "diagnostics": [], "goals": [],
 "advice": "All conditions are established. Stop editing this file."}

$ aleth run attend.ax attend 2 2 '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨⟨1.0, 2.0⟩, ⟨3.0, 4.0⟩⟩'
{"state": "ran", "result": [[1.6604769013466862, 2.6604769013466862], [2.3395230986533138, 3.3395230986533138]]}

$ aleth emit attend.ax --lang torch
def attend(T, D, q, k, v):
    return _matmul(_softmax(_mscale(torch.rsqrt(_float(D)), _matmul(q, _transpose(k)))), v)
```

With identity queries and keys the scores are the identity scaled by 1/√2, and the result can be
worked out by hand: each row is a mix of the two rows of `V`. The numbers above are that mix.

A shape mistake needs no run at all. `examples/shapes.ax` is the same program with keys of another
width, and the checker names the length that cannot be two things:

```
{"code": "E-TYPE",
 "message": "the shapes of the arguments of `matmul` do not agree: a length would have to be D and E at the same time"}
```

### What the checker established there, and what it did not

Established, for every input that satisfies the signature:

* the shapes fit at every step (`T × D` with `D × T` gives `T × T`, and so on);
* the sequences are non-empty and the scale factor is positive (from the contract of `rsqrt`);
* each row of the attention weights is non-negative and sums to 1 (from the contract of `softmax`).

Not established, and worth saying out loud:

* **That this is what the paper means.** The checker cannot read. It would accept
  `1.0 / toRealPos D` as the scale just as happily, because nothing in the types says "square root".
  Faithfulness is the scientist's review of the equation sheet (`aleth show`), plus `run` on inputs
  with a known answer, plus `aleth test --impl` against a reference implementation outside Aleth.
* **Agreement in floating point.** The checker reasons over the real numbers; the backends compute
  in float64. `W-FLOAT` warns when a closed comparison is true for the reals and false in float64.
  `aleth test` reports the same code when a condition the checker proved fails on an input it drew,
  in float64 or in emulated float32.
* **Anything about training, speed, or a GPU.** Those are outside the language for now.

## A second example, where the loop catches something

RMSNorm (Zhang & Sennrich, 2019, equation 9) divides by the root of the mean square *plus ε*. The
agent drafts it with a hole for the scale factor and tries the fill without ε first:

```
$ aleth fill rmsnorm.ax --hole scale --with 'rsqrt (mean_square n x)' --expect-hash HASH
{"state": "refused", "applied": false, "diagnostics": [{"code": "E-FRAGMENT", "needed": "mean_square n x > 0",
  "message": "`mean_square n x` (to be passed as argument 1 of `rsqrt`) must satisfy `mean_square n x > 0`, …"}]}

$ aleth fill rmsnorm.ax --hole scale --with 'rsqrt (mean_square n x + e)' --expect-hash HASH
{"state": "done", "applied": true, "assumed": ["sum"]}
```

The mean square is known to be non-negative, not positive: an all-zero input makes it zero, which is
why the paper adds ε. The checker does not know that either; it knows only that `> 0` does not follow
from `≥ 0`. And the report says what the file assumes: that a sum of non-negative numbers is
non-negative, declared as a contract because the checker cannot derive it (`examples/rmsnorm.ax`).

## From code back to equations

The loop runs the other way too. A reference implementation exists — in a paper's supplementary
material, in a framework, in a notebook — and the question is what it computes and under which
conditions. The agent transcribes it into Aleth, one definition with one signature each, until the
checker says `done`, and then holds the two against each other:

```
bin/aleth test FILE FUNCTION --impl PATH[:NAME]     # the original, on random admissible inputs
bin/aleth show FILE --format md                     # the equations the code computes
```

Every input the test draws is checked against the signature before it is used, so an input that
makes the two disagree is one the proof allows. That makes a disagreement a finding rather than a
toss-up: the transcription left something out, or the original does not do what it is said to.
An attention with its scaling left out disagrees on an input the test draws, and the input is
reported. `--rtol` and `--atol` (default `1e-9`) say how far a different order of operations may
stray before it counts. What comes out at the end is the documentation the code never had: the
equations, the conditions each needs, and what is taken on trust.

## Testing an implementation

`aleth test` makes the same comparison between the implementations Aleth has itself: the code
`emit` writes, the same with `--checked`, the PyTorch backend where PyTorch is installed, and an
implementation of the scientist's own. Alongside them it runs the program once more in emulated
single precision, to show where a condition proved over the real numbers stops holding on a
machine: `exp` has the contract `r > 0`, and `aleth test` finds `exp(−800.0)` coming out as `0.0`.

Three reports come out of it, and they mean different things:

| Report | Meaning | What to do |
|---|---|---|
| a candidate `disagree`, with a `counterexample` | an implementation does not compute the checked equations | it is a bug in an implementation: run the counterexample with `aleth run` |
| `W-FLOAT` | a condition that holds over the real numbers failed in float arithmetic | it is a fact for the scientist: report the input, and ask whether the condition needs a margin |
| `W-RUN` | an input the signature allows was not run: the interpreter could not, or it took longer than `--seconds-per-case` | raise `--seconds-per-case` or lower `--size`, and say what was skipped |

A clean run is evidence only about the inputs that were drawn.

## An experiment on record

What a program computes is proved. What training with it achieves is measured, and a measurement
needs the same rule as a program: the gates decide, the agent proposes. `examples/gradient.ax` is
least squares fitted by gradient descent: `loss`, one `step`, and `train`, which takes `k` steps.
Its learning rate is a constant under a condition, because on one observation a step multiplies the
error by `1 − 2·a·x²`:

```
rate : {a : ℝ | a > 0 ∧ a·4.0 < 1.0}
```

| Gate | Question | Decided by |
|---|---|---|
| `check` | Is the program `done`? | The kernel |
| `gate` | Do the configuration's constants satisfy the conditions the program states? | The kernel, on a copy with them substituted |
| `test` | Do the implementations compute the checked equations? | `aleth test`, on 20 inputs |
| `run` | Was each seed run by the command, under its budget? | A manifest for each seed |
| `result` | Do the records meet the criterion? | The criterion in the task file, read before anything runs |

The second gate is where a hyperparameter meets its condition. `aleth gate examples/gradient.ax
--set rate=0.3` is refused, with the arithmetic:

```
E-RESULT  `0.3` must satisfy `0.3 > 0 ∧ 0.3·4.0 < 1.0`, and that does not follow from what is known here.
          walkthrough: 0.3·4.0 = 1.2      0.3·4.0 < 1.0 = false
```

The criterion comes before the run, in a task file, and it is the scientist's:

```json
{"name": "linear-regression",
 "goal": "Fit y = 2x from 12 exact points by gradient descent, one step on each observation in each of five epochs, so that the mean squared error over 200 held-out points is at most 1e-6.",
 "program": "examples/gradient.ax", "function": "train",
 "criterion": {"metric": "heldout_mse", "at_most": 0.000001, "seeds": 3}}
```

The experiment says what to run: the program and the function, the backend, the constants the gate
sets, the seeds, the budget per seed, and the command, in which `{python}`, `{model}` (the checked
code generated from the gated program), `{program}`, `{seed}`, `{out}`, `{run}` and `{config}` are
filled in:

```json
{"name": "linear-regression", "task": "tasks/linear-regression.json",
 "program": "examples/gradient.ax", "function": "train", "backend": "python",
 "gate": {"constants": {"rate": 0.1}}, "seeds": [1, 2, 3], "budget": {"seconds_per_seed": 60},
 "command": "{python} experiments/linear_regression.py --model {model} --seed {seed} --out {out}"}
```

```
$ aleth experiment experiments/linear-regression.json --dry-run
{"state": "ready", "gates": ["check", "gate", "test"], "seeds": [1, 2, 3],
 "test": {"cases": 20, "state": "done", "disagreed": []}, "commands": ["… --model .aleth/runs/…/model.py --seed 1 …"], …}

$ aleth experiment experiments/linear-regression.json
{"state": "pass", "name": "linear-regression", "run": ".aleth/runs/20261226T075117-linear-regression",
 "met": 3, "needed": 3, "void": null, "report": ".aleth/runs/20261226T075117-linear-regression/report.md", …}
```

A dry run passes the gates and runs nothing; what the gates produced is kept, in a run directory
with no seeds. A run directory is written once and never rewritten: the program with the
configuration's constants in it, the model, the test, the task and the experiment, and for every
seed its log, its `metrics.jsonl` and a manifest with the command, the exit status and the times.
`experiment.json` holds the hash of the program, the model, the task, the experiment, the run
script and the three kernel files. At the end come `result.json` and `report.md`:

```
**Result: pass.** 3 of 3 seeds met the criterion (`heldout_mse` at most 1e-06).

| seed | status | seconds | heldout_mse | meets |
|---|---|---|---|---|
| 1 | ran | 0.04 | 1.93004e-19 | yes |
```

The same experiment with one epoch instead of five runs to the end and fails: `0 of 3 seeds met the
criterion`, its errors between `1.5e-4` and `2.9e-4` against a bound of `1e-6`. That is a result to
report with its numbers, not something to repair by editing the task. A kernel file that changes
while a run is on makes the run `void`: what was checked is not what is checked now.

### Who does what

The three parties from the top of this page are still the parties. In an experiment the agent's
part splits into roles, and it helps to keep them apart, because a different gate stands behind
each one:

| Role | Does | Stands behind it |
|---|---|---|
| The scientist | Writes the goal and the criterion, before any run; reads the report | The task's hash is in the record, for anyone to compare with the file later |
| The transcriber | Writes the program from the paper or the code, and brings back what the source is silent about | `check`: the kernel |
| The adversary | Offers what should be refused: a rate of `0.3`, an implementation with a factor missing, an input like `-800.0` | `gate` and `test`: a refusal is the pass |
| The engineer | Writes the run script: what it logs, what it writes to `metrics.jsonl` | `run`: the manifest records whatever the script did |
| The experimenter | Writes the experiment, dry-runs it, runs it, and leaves the rest alone | `result`: the criterion |
| The analyst | Reads `result.json` and `report.md`, and reports the numbers with the run directory | The scientist, who can read the same files |

One agent can take every role in turn. What it cannot do is take the scientist's.

### What an experiment on record does not establish

* **That the metric measures the goal.** `heldout_mse` is a number the run script wrote. Whether
  those held-out points and that loss are the right measure of "fits y = 2x" is the scientist's
  review.
* **That the next run passes.** Three seeds met the criterion: the three that were run.
* **That the PyTorch path works.** `experiments/torch_train.py` is valid Python and has never been
  run, because PyTorch is not installed where this repository is developed.
* **Anything about agents.** The harness records and judges experiments. It does not run agents,
  and it does not score them.

## The repository as an agent uses it

Three things make the repository work for an LLM agent without being told about it again:

| Where | What it does |
|---|---|
| `AGENTS.md` | Read first, in every session: the rules (install nothing, Python 3.9, commit only when asked), the trust boundary, how the kernel decides, how to report |
| `.agents/skills/paper-to-program/` | The workflow above as a skill, triggered by talk of implementing a paper, a layer or an equation |
| `.agents/skills/run-an-experiment/` | Taking a checked program through an experiment as a skill: the task, the gates, the run record, and how to report it |
| `bin/aleth` | The protocol: twelve commands, one JSON document each, every edit anchored to the hash of the report that was last read |
| `tasks/`, `experiments/` | What an experiment is for and what it runs. The records stay in `.aleth/runs/`, which is not committed |
| `docs/reference.md` | The equation sheet of the prelude and every example, written by `aleth show`; `ci.sh` fails when it is stale |

The protocol is the part that keeps an agent honest. It cannot edit its way to `done` without the
kernel seeing every change; a stale hash is refused instead of landing in the wrong place; and
checking the same text twice answers `I-UNCHANGED` rather than printing the errors as if they were
news. The repo ships examples in each state (`examples/*.ax`) so an agent can learn the loop by
running it.

For the codebase itself the same loop applies to changes: the kernel (`solve.py`, `kernel.py`,
`syntax.py`) is trusted and not verified, so it is changed only with a test that fails first. The
sign layer is checked against exact evaluation on thousands of random programs in
`tests/test_signs.py`, and the Python backend against the interpreter in `tests/test_emit.py`. What
was built around the kernel is held the same way: the emulated float32 against IEEE single
precision, operation by operation (`tests/test_difftest.py`); the equation sheet against the
program it displays (`tests/test_show.py`); and the harness against experiments that must be
refused and ones that must pass (`tests/test_experiment.py`).
