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
| `examples/*.ax` | Small programs; several are deliberately unfinished | Each has an expected state in `ci.sh`. |
| `tests/` | The suite | Add a test with every change. |
| `docs/` | `workflow.md` (how scientists and agents work together) and the infographics | Keep in step with the code. The `*.svg` files are the sources; `README.md` embeds the `*.png` renders of them (GitHub does not proxy SVG on a private repository). After editing an SVG, re-render its PNG, for example with the Brave app headless: `"/Applications/Brave Browser.app/Contents/MacOS/Brave Browser" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 --window-size=W,H --screenshot=docs/f.png file:///…/docs/f.svg` (W,H from the svg tag; nothing may be installed to do this). |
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
check → read state → repair (the printed `apply` command) / fill / calc → check → … → done → run → emit
```

For turning a paper into a program, use the `paper-to-program` skill in `.agents/skills/`.

## When you report

Say what was proved and what was not. In particular: a `done` report proves the program over the
real numbers with each primitive's contract assumed; the backends compute in float64; the PyTorch
backend is only checked for valid Python here, because PyTorch is not installed. Say when a test
failed, when a step was skipped, and what you could not verify.
