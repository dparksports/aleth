---
name: run-an-experiment
description: Take a checked Aleth program (.ax file) through an experiment on record — write the task and its criterion before any run, put each hyperparameter under a condition the gate checks, write the run script and the experiment, pass the gates (check, gate, test), run the seeds, and report the numbers from the run record. Use whenever the user mentions training, testing, validating or benchmarking a model, network or algorithm with Aleth; an experiment, a run, seeds, a learning rate or another hyperparameter, a metric, a criterion, a baseline or a budget; "does it converge", "run it for three seeds", "is it better than the last one" — even if they do not say "experiment" or "Aleth".
---

# Run an experiment

You are working with a scientist or research engineer. They own the goal and the criterion: what
"works" means for this model, written down before anything runs. You own the rest: the program's
being `done`, the run script, the configuration, the run, and a report in which every number names
the file it is read from. The gates own the verdicts. An experiment that fails its criterion is a
finished experiment, not a broken one.

Work from the repository root (where `bin/aleth` is). `docs/workflow.md` has the worked example
this skill follows, and `tasks/linear-regression.json` with `experiments/linear-regression.json`
are that example's files.

## 1. The program is `done`, or there is nothing to run

```
bin/aleth check FILE
```

Any other state stops you here: report it, and go back to the `paper-to-program` skill. The
harness runs nothing whose report is not `done`, because a measurement of a program with a hole in
it measures nothing.

## 2. Write the task, and its criterion, before any run

A criterion written after the numbers are in measures nothing, so this step comes first, and the
criterion is the scientist's. A task is `tasks/NAME.json`:

```json
{"name": "linear-regression",
 "goal": "Fit y = 2x from 12 exact points by gradient descent, one step on each observation in each of five epochs, so that the mean squared error over 200 held-out points is at most 1e-6.",
 "program": "examples/gradient.ax", "function": "train",
 "criterion": {"metric": "heldout_mse", "at_most": 0.000001, "seeds": 3}}
```

`metric` is a key the run script writes. The bound is `at_most` or `at_least`. `seeds` is how many
of the experiment's seeds must meet it: all of them when it is left out.

* Take the bound from the paper or the request. When neither gives one, ask the scientist. Never
  choose a bound that a run you have already seen will pass.
* When the goal changes, write a new task and say what changed. Every run record holds the hash of
  the task it was judged by, so a criterion edited afterwards can be seen by anyone.

## 3. Put each hyperparameter under a condition, in the program

A learning rate, a scale, a width: each is a constant whose type says what the program needs of it
(`rate : {a : ℝ | a > 0 ∧ a·4.0 < 1.0}` in `examples/gradient.ax`), and the experiment sets it.
The gate substitutes the value into a copy of the program, and the kernel checks the copy. Offer a
value that should be refused before you trust the ones that pass:

```
bin/aleth gate examples/gradient.ax --set rate=0.3                      # one value
bin/aleth gate examples/gradient.ax --config experiments/NAME.json      # an experiment's own constants
```

`state: passes`, or `errors` with the kernel's arithmetic (`0.3·4.0 = 1.2   0.3·4.0 < 1.0 =
false`). A refusal is the gate doing its job. Change the value, or show the scientist that the
condition in the program is the wrong one. Nothing in between needs fixing, and there is nowhere to
override it.

When the scientist asks to relax a condition, it is theirs to relax: it states what the program
needs, and they may decide a weaker guarantee is enough. Answer in the program, not around it.
Derive the new condition, write the derivation in the comment above it, and say what guarantee was
given up. Change the program file itself, so that `check` sees it and the run record holds the new
hash. Keep the criterion as it was, so that one thing changes at a time. If you cannot justify the
new condition, say so and stop: a condition deleted to let a value through is not a condition.

## 4. Write the run script and the experiment

The script draws the data, loads `{model}` (the checked code generated from the gated program),
runs it, and writes one JSON object per line to `{out}/metrics.jsonl`, with the criterion's `metric`
among the keys. The last value written for the metric is the seed's result. The directory `{out}`
exists already. `experiments/linear_regression.py` does all of this in 52 lines; copy its shape.

The experiment is `experiments/NAME.json`:

```json
{"name": "linear-regression", "task": "tasks/linear-regression.json",
 "program": "examples/gradient.ax", "function": "train", "backend": "python",
 "gate": {"constants": {"rate": 0.1}}, "seeds": [1, 2, 3], "budget": {"seconds_per_seed": 60},
 "command": "{python} experiments/linear_regression.py --model {model} --seed {seed} --out {out}"}
```

* `task` is optional. Without one the experiment states its own `criterion`, still before the run.
* `backend` is `python` or `torch`. `experiments/torch_train.py` is the template for the PyTorch
  backend. Where PyTorch is not installed, say that the torch code was only generated.
* The command runs without a shell. It is split before the paths go in, so `{python}`, `{model}`,
  `{program}`, `{seed}`, `{out}`, `{run}` and `{config}` are each one argument, whatever is in them.
* `budget.seconds_per_seed` is a wall-clock limit for each seed. A seed that uses it is recorded as
  `timeout`.
* `baseline` is the run directory of an earlier experiment. The report then says whether this one
  was better, on the seeds the two share.
* Paths in the experiment and in the task are relative to where you run the command, which is the
  repository root. `--runs DIR` keeps the records somewhere else; the default is `.aleth/runs/`.

## 5. Dry run, then run

```
bin/aleth experiment experiments/NAME.json --dry-run
bin/aleth experiment experiments/NAME.json
```

The exit status is 0 for `pass` (or `ready`, after a dry run), 2 for `fail` or `void`, and 1 for a
refusal. Each refusal says which gate closed:

| Report | Gate | Meaning |
|---|---|---|
| `refused`, `E-CONFIG` | before any | The experiment file is missing or misstates something, or its task asks for more seeds than it has. The message names it. No record was made. |
| `refused`, `E-GATE` | check, gate | The kernel refuses the program with this configuration in it. Read `gate.diagnostics`. |
| `refused`, `E-EMIT` | before any | A backend cannot translate the program: a contract declared with `prim` is the scientist's promise, not code. Nothing was run. |
| `refused`, `E-TEST` | test | An implementation disagreed with the reference before anything ran. Read `test.json` in the run directory. |
| `refused`, `E-SAMPLE` | test | No admissible input could be drawn for the program's signature. The record says so. |

A dry run passes the three gates and writes what they produced to a run directory with no seeds.
Read its `commands` to see exactly what would run.

## 6. Read the result from the record

The run directory is under `.aleth/runs/` (not committed), named by the time in UTC and the
experiment's name. It is written once. Read it; never rewrite it:

| File | Holds |
|---|---|
| `result.json` | `state`, `met` and `needed`; for each seed its status, its seconds, the metric and `meets` |
| `report.md` | The same in words, with the goal, the gates and the hashes |
| `seed-N/manifest.json` | The command as run, the exit status, the times, every metric line |
| `seed-N/log.txt` | Everything the command printed |
| `experiment.json` | The configuration, the task, the hashes, and `refused` or `void` when either applies |
| `program.ax`, `model.py`, `test.json` | The program with the constants in it, the code generated from it, the test's report, with its `warnings` |

A seed's status is `ran`, `failed`, `timeout` or `no metrics`. A run can be complete and still
fail, and a run whose kernel changed while it was on is `void`.

## 7. Report back precisely

Tell the scientist, in this order:

1. What was run: the program and its hash, the function, which constants were set to what, the
   task and its criterion, the seeds, the budget.
2. The gates: that the kernel passed the configuration, and on how many inputs the implementations
   agreed with the reference.
3. The result, read from `result.json`: the state, how many seeds met the criterion out of how
   many, the metric for each seed, and the run directory.
4. What was not run or not established: seeds that failed or timed out, `void`, every `W-FLOAT`
   and `W-RUN` in `test.json`, PyTorch code that was only generated, and that the record says
   nothing about seeds that were not run.
5. Against a baseline: better on how many of the shared seeds, worse on how many.
6. What you would change next.

## When a run fails its criterion

That is the result, and it is worth as much as a pass. Report it with its numbers. You may then
propose: another configuration, through the gate again; more epochs in the script; other seeds; a
longer budget. Each is a new experiment with a new record, and the report says what changed since
the last one and why.

What you may not do, because it would make every record before it worthless:

* edit a task's criterion, bound or seeds after a run, to turn a `fail` into a `pass`;
* edit or delete anything in a run directory;
* edit `aleth/kernel.py`, `aleth/solve.py` or `aleth/syntax.py` to get a configuration past a gate;
* report a claim about a run without naming its run directory.

If a gate is wrong, say so with the program and the configuration that show it, and stop.
