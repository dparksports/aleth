"""Aleth: a checker for math-shaped programs, with an agent in the loop.

Layout
    syntax.py   lexer, parser, canonical printer
    solve.py    decision procedure for linear integer arithmetic with Booleans   (kernel)
    kernel.py   type checker and obligation generator                           (kernel)
    helpers.py  hole filler, repairs, anchored edits, loop memory               (allowed to be wrong)
    eval.py     interpreter                                                     (allowed to be wrong)
    emit.py     code generation to Python and PyTorch                             (allowed to be wrong)
    cli.py      the command-line protocol an agent uses
"""

VERSION = '2026.12.25-2'
