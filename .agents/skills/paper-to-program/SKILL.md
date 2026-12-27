---
name: paper-to-program
description: Turn a published paper's equation, layer or architecture into a checked Aleth program (.ax file) — types first, holes for what is not settled, and the checker's report as the to-do list. Use whenever the user mentions implementing a paper, an equation, a network layer or an architecture (attention, MLP, normalization, a loss, a scheduler), writing or fixing an Aleth program, or checking, running or emitting a .ax file — even if they do not say "Aleth".
---

# Paper to program

You are working with a scientist or research engineer. They own the intent: what the model is, what
the paper claims, which conditions are genuinely assumed. You own the draft and the loop: writing
the program, driving the checker, and bringing back a precise question whenever the paper does not
settle something. The checker owns the verdict. Nothing is finished because it looks right; it is
finished when `aleth check` says `done`.

Work from the repository root (where `bin/aleth` is).

## 1. Write down what the paper says

Before any code, restate the piece you are implementing in the paper's own terms and put it in a
comment above the definition, with the equation number:

```
-- Attention(Q, K, V) = softmax(QKᵀ / √d_k) V
-- Vaswani et al., "Attention Is All You Need" (2017), equation 1.
```

List the conditions the paper states in passing or takes for granted: a width that is a multiple of
the number of heads, a sequence that is non-empty, a scale that is positive, a logarithm or square
root whose argument is positive. These become types. If a condition is missing from the paper,
that is a question for the scientist, not something to invent.

## 2. Write the signature first, then the body

The signature is the intent; the body is the implementation. Put shapes in the signature
(`Vec T (Vec D ℝ)`), and conditions in parameter and result refinements:

```
attend : (T : ℤ | T > 0) → (D : ℤ | D > 0) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ) → Vec T (Vec D ℝ)
attend T D q k v ≔ matmul (msoftmax (mscale (rsqrt (toRealPos D)) (matmul q (transpose k)))) v
```

Write `?name` for any part you have not settled; each hole becomes a goal that says exactly what is
known at its position. Save the file with a `.ax` extension.

Notation you will need (the full table is in `README.md`):

| You write | It means |
|---|---|
| `f : (n : ℤ \| n > 0) → {r : ℝ \| r ≥ 0}` | a function with a precondition and a result condition |
| `ℝ`, `ℤ`, `𝔹` | real numbers, integers, Booleans; `0.5` is real, `0` is an integer |
| `Vec n τ` | a sequence of `n` elements of type `τ`: a vector, or with `Vec n (Vec m ℝ)` a matrix |
| `⟨1.0, 2.0⟩`, `v[i]`, `#v` | a sequence literal, element `i` (from 0), the length |
| `map f v`, `zipWith f u v`, `fold f e v`, `tabulate n f`, `slice v lo hi`, `concat u v` | sequence operations; `f` is a named function |
| `if c then a else b`, `let x ≔ e in b`, `a \| c ≔ …` | a conditional, a local binding, a guarded clause |
| `prim name : type` | a primitive you promise the backend implements; reported under `assumed` |

The standard prelude provides `exp log sqrt rsqrt sigmoid tanh relu abs`, `toReal round`, `sum min
max dot norm vscale vadd matmul mvmul madd mscale transpose softmax msoftmax`. Their dimensions are
inferred from the arguments and never written (`softmax v`, `matmul q k`). A definition in the file
with the same name replaces a prelude primitive.

## 3. Check, and read the whole report

```
bin/aleth check FILE
```

The state is `errors`, `goals` or `done`. For each diagnostic read `message`, `needed`, `known`,
`counterexample` and `walkthrough` before acting. The question each one asks is always the same:

*Does the paper make this condition true?*

* **Yes** — then say so in the program: add it to a parameter's refinement, to a guard, or choose
  the expression that has it. Do not add it as an assumption the paper does not give.
* **No, the program is wrong** — fix the program.
* **The paper is silent** — stop and ask the scientist, quoting `needed` and `counterexample`.
  Leave a hole if that lets the rest go on.

Codes you will meet: `E-COND` (a condition is missing), `E-RESULT` (the result does not satisfy its
type), `E-COVER` (some input matches no clause), `E-TYPE` (shapes or sorts do not fit; the message
names the length that would have to be two things), `E-FRAGMENT` (the checker cannot decide; it is
not saying the program is wrong), `W-FLOAT` (true for the reals the checker reasons about, false in
float64 — compare with a tolerance or on integers).

When a diagnostic offers a repair with an `apply` command, run that command as printed. It is
anchored to the hash of the report you just read; if the file changed, it is refused and you check
again instead.

## 4. Fill the holes

```
bin/aleth goal FILE --hole H --expect-hash HASH     # everything known at the hole
bin/aleth calc FILE --hole H --expect-hash HASH --apply   # let the checker compute a value
bin/aleth fill FILE --hole H --with 'EXPR' --expect-hash HASH [--dry-run]
```

A fill is written only after the kernel has re-checked the whole file with it in place. A refusal
leaves the file alone; read its `diagnostics`, which are located inside what you proposed.

## 5. Know when to stop editing, and what comes after

`done` arrives with the instruction to stop editing the file. Then, and only then:

```
bin/aleth show FILE --format md --output FILE.md  # every definition as an equation, for the scientist's review
bin/aleth test FILE FUNCTION                      # do the implementations compute the checked equations
bin/aleth run FILE FUNCTION ARGS…                 # sanity-check against numbers you can verify
bin/aleth emit FILE --lang python --checked       # starter code that names its equation and asserts its contract
```

Give the scientist the equation sheet beside the paper: each definition with the conditions it
needs, what it gives, and the primitives it trusts through everything it calls. A card that is not
the paper's equation means the program or your reading of the paper is wrong, and the scientist
decides which. Run the program on the smallest input where you know the answer (an identity matrix,
a one-element sequence) and compare. `emit` gives a literal translation, not tuned code: a starting
point for the research engineer. An experiment on the program is the `run-an-experiment` skill.

If the same text is checked twice, the report says `I-UNCHANGED`. That is the signal to change
something or to report, not to check again.

## 6. From code, the same loop

When the starting point is an implementation rather than a paper (a reference in a framework, a
notebook, supplementary material), transcribe it: one definition with one signature each, a comment
naming the function and the line it came from, and steps 2 to 5 as above. Then hold the two against
each other:

```
bin/aleth test FILE FUNCTION --impl PATH[:NAME]    # the original, on random admissible inputs
```

Every input is checked against the signature before it is used, so a disagreement is a finding:
the transcription left something out, or the original does not do what it is said to. Bring the
input that found it to the scientist. `--rtol` and `--atol` say how far a different order of
operations may stray before it counts. What comes out at the end is the documentation the code never
had: the equations, the conditions each needs, and what is taken on trust.

## 7. Report back precisely

Tell the scientist, in this order:

1. What the checker established (the file says `done`, or which errors and goals remain).
2. What it could not decide (`E-FRAGMENT`), quoted.
3. What was assumed: primitives declared with `prim` (listed under `assumed` in the report), and
   any condition you added on the scientist's word. A primitive declared with `prim` that no backend
   implements is a promise, not code: it can be checked and written out, and not tested, emitted or
   run.
4. What is outside the proof: the checker reasons over the real numbers and the backends compute
   in float64; nothing is proved about training, randomness, or speed; the PyTorch output was not
   executed here unless you actually ran it.
5. Where the paper was silent, and what you did about it.
6. What `test` found, if it was run: how many inputs were drawn, every disagreement with its
   input, and every `W-FLOAT` and `W-RUN`.

Never edit `aleth/kernel.py`, `aleth/solve.py` or `aleth/syntax.py` to make a program pass, and
never weaken a signature to reach `done`: the value of the loop is that `done` means something. If
the checker is wrong, say so with the program that shows it, and stop.

## Not in the language

Randomness and input/output, differentiation and optimizers, general loops and lambdas, and
execution on a GPU. If the paper needs them, write the surrounding structure in Aleth, check the
shapes and conditions there, and say which parts are outside.
