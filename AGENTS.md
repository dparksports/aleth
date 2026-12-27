# Aleth

A small programming language written in mathematical notation, built around branch conditions and
logic, with a checker that an agent can work with. Standard library only, Python 3.9 or newer.

Read this first. It says what is where, what you may change, and how to work on the repo.

## Ground rules

* **Install nothing.** No Homebrew, no MacPorts, no `pip install`. Python 3.9 is the system
  interpreter and the code must run on it: standard library only, no `X | Y` type syntax at runtime,
  no `match` statements. Nothing needs PyTorch, NumPy or a network.
* **Commit, push and release only when asked.** A release is a date tag (`vYYYY.MM.DD`) and is cut
  only after `./ci.sh` is green.
* Before deleting or overwriting something, look at it.

## Try it

```
bin/aleth check examples/sign.ax        # a report in JSON: state, diagnostics, goals, hash
bin/aleth check examples/attention.ax   # "Attention Is All You Need", equation 1: done
bin/aleth check examples/shapes.ax      # a shape error, naming the length that cannot be two things
bin/aleth check examples/numbers.ax     # a wrong hyperparameter, with the arithmetic shown
bin/aleth run examples/attention.ax attend 2 2 '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨⟨1.0, 0.0⟩, ⟨0.0, 1.0⟩⟩' '⟨⟨1.0, 2.0⟩, ⟨3.0, 4.0⟩⟩'
bin/aleth emit examples/mlp.ax --lang torch     # starter PyTorch code
bin/aleth show examples/gradient.ax --format md # every definition as an equation, with what it needs and trusts
bin/aleth test examples/attention.ax attend     # do the implementations compute the checked equations
bin/aleth gate examples/gradient.ax --set rate=0.3        # refused by the kernel, with the arithmetic
bin/aleth experiment experiments/linear-regression.json   # gated, tested, run on record, judged by its task
python3 -m unittest discover -s tests   # the suite
./ci.sh                                 # everything a release needs
```

`bin/aleth` is `python3 -m aleth` with the path set. Pass arguments to `run` in Aleth's notation;
a negative number written with the ASCII `-` needs `--` in front of the arguments, the symbol `−`
does not.

## Layout

| Path | What it is | If you change it |
|---|---|---|
| `aleth/solve.py` | Decision procedure for linear integer arithmetic with Booleans | **Kernel.** Trusted, not verified. A bug can accept a wrong program. Change only with a test that fails first. |
| `aleth/kernel.py` | Types, obligations, the prelude, and deciding conditions (`decide`) | **Kernel.** Same rule. |
| `aleth/syntax.py` | Lexer, parser, canonical printer | **Kernel** in effect: a misread program is a wrong program. |
| `aleth/helpers.py` | Hole filling, repairs, anchored edits, loop memory, `emit` and `run` at the command level | Allowed to be wrong: it only proposes, and the kernel re-checks. |
| `aleth/eval.py` | Interpreter | Allowed to be wrong. |
| `aleth/emit.py` | Code generation to Python and PyTorch, and the Python runtime the interpreter uses | Allowed to be wrong. |
| `aleth/cli.py` | The command-line protocol | Allowed to be wrong. |
| `aleth/show.py` | The equation sheet (`aleth show`): each definition as an equation with what it needs, gives and trusts. The docstrings and the `--checked` assertions in generated code are built from the same cards | Allowed to be wrong: it displays what the kernel accepted. |
| `aleth/difftest.py` | `aleth test`: admissible inputs drawn at random, every implementation compared, float32 emulated | Allowed to be wrong: it can miss a bug, and says nothing about inputs it did not draw. |
| `aleth/experiment.py` | `aleth gate` and `aleth experiment`: the gates, the run records under `.aleth/runs`, the result | Allowed to be wrong. It records what happened and measures it against the task; it proves nothing. |
| `examples/*.ax` | Small programs; several are deliberately unfinished | Each has an expected state in `ci.sh`. |
| `tasks/*.json` | A goal and a criterion for an experiment, fixed before any run | Never change a criterion after a run. Write a new task and say why. |
| `experiments/` | An experiment's configuration (JSON), its run script, and the PyTorch training template | Paths are relative to the repository root. `torch_train.py` has never been run: PyTorch is not installed here. |
| `tests/` | The suite | Add a test with every change. |
| `.agents/skills/` | `paper-to-program` and `run-an-experiment`: how an agent works through the protocol | Keep in step with the commands. |
| `docs/` | `workflow.md` (how scientists and agents work together), the infographics, and `reference.md` (every example's equations) | Keep in step with the code. `reference.md` is generated, not edited: `bin/aleth show --prelude examples/*.ax --format md --output docs/reference.md`; `ci.sh` fails when it is stale. The `*.svg` files are the sources; `README.md` embeds the `*.png` renders of them. After editing an SVG, re-render its PNG, for example with the Brave app headless: `"/Applications/Brave Browser.app/Contents/MacOS/Brave Browser" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 --window-size=W,H --screenshot=docs/f.png file:///…/docs/f.svg` (W,H from the svg tag; nothing may be installed to do this). `README.md` embeds the figures from `cdn.jsdelivr.net/gh/dparksports/aleth@main/docs/…`, which GitHub proxies through camo, because `raw.githubusercontent.com` can answer `503 Backend.max_conn reached` to some requests and not others (seen 2026-12-25 and 2026-12-26). jsDelivr caches for about a day: after re-rendering a figure, purge it first (`curl https://purge.jsdelivr.net/gh/dparksports/aleth@main/docs/f.png`) before expecting the README to show it. |
| `README.md` | The language, the guarantees, the limits | Same. |

## The trust boundary is the design

The kernel decides; everything else proposes. Nothing reaches a program file until the kernel has
re-checked the whole file with the proposal in place. When you change anything outside the three
kernel files, that property is what must survive. When you change a kernel file:

* Add the failing case to `tests/` first, see it fail, then fix.
* Never make the kernel accept more by guessing. When it cannot decide, it says `E-FRAGMENT`.
* A counterexample must be a real input. `Checker.breaks` verifies one by exact evaluation before
  it is reported; keep that.
* `tests/test_signs.py` checks the sign layer against exact evaluation on thousands of random
  programs. Run it after touching `Logic` or `Checker.decide`.

## How the kernel decides a condition

`Checker.decide` builds a `Logic` and asks `solve.py`. Three layers, each used where the previous
one does not reach:

1. Linear integer arithmetic, exactly (`Logic.poly`).
2. Closed terms, by exact rational value (`Logic.value`).
3. The sign of a term that is neither: positive, negative or zero. Terms get atoms; the solver is
   given only atoms and facts, never the rules, because its case enumeration could not afford them.
   The rules live in `Logic.close` (a closure over facts) and in a split on the sign of up to four
   unknown variables. This layer can fail to prove something; it cannot prove something false.

A diagnostic that reports a failure carries `needed`, `known`, `counterexample` and, where numbers
are involved, `walkthrough` (each false comparison with the values of its sides).

## Working on a program (as the agent in the loop)

Use the protocol, not raw edits, so that every change is anchored and re-checked:

```
check → read state → repair (the printed `apply` command) / fill / calc → check → … → done
      → show → test → emit → run
```

`done` is not the end of the work:

* `show` writes every definition out as an equation, beside what it needs, gives and trusts, so
  that a reader can compare it with the paper. When a card is not the paper's equation, the program
  or the reading of the paper is wrong: find out which before going on.
* `test` compares the implementations on admissible inputs drawn at random. A disagreement is a bug
  in an implementation, reported with the input that found it. `W-FLOAT` is a condition that holds
  over the real numbers and failed in float arithmetic: a fact for the scientist, to be reported,
  not tuned away in silence. A clean run says nothing about the inputs that were not drawn.
* `emit --checked` writes code that names the equation it came from and asserts its contract. An
  implementation of the scientist's own goes in with `test --impl` and is held to the program.
* `run` is a look at one input. It proves nothing.

For turning a paper into a program, use the `paper-to-program` skill in `.agents/skills/`.

## Working on an experiment (as the agent in the loop)

```
write the task, with its criterion → write the experiment → experiment --dry-run (check, gate, test)
      → experiment → read result.json and report.md → report back
```

The `run-an-experiment` skill in `.agents/skills/` has the steps, and `docs/workflow.md` the roles
and the worked example. `aleth gate` shows what a configuration does to a program before any
experiment exists. The rules:

* The gates are the kernel's. A configuration the gate refuses is refused: change the configuration,
  or show that the condition in the program is wrong. Never edit a kernel file, a task's criterion
  or a run record to get past a gate.
* A run that fails its criterion is a result. Report it with its numbers. Other seeds, a longer
  budget or another command make a new experiment: say what changed and why.
* Read a run's outcome from its `result.json`, never from your own account of what was meant.

## When you report

Say what was proved and what was not. In particular: a `done` report proves the program over the
real numbers with each primitive's contract assumed; the backends compute in float64; the PyTorch
backend is only checked for valid Python here, because PyTorch is not installed. Say when a test
failed, when a step was skipped, and what you could not verify.

For a `test`: how many inputs were drawn, every disagreement with its input, every `W-FLOAT` and
`W-RUN`. For an experiment: the run directory, whether its records met the task's criterion and on
how many seeds, and `void` when a kernel file changed during the run. Say when PyTorch code was
read and never run.
