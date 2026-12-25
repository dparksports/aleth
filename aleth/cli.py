"""Command line: the protocol an agent uses to work with the checker.

    aleth check FILE                       report: state, diagnostics, goals, hash
    aleth goal  FILE --hole H --expect-hash H   one goal with everything known at the hole
    aleth calc  FILE --hole H --expect-hash H [--apply]   let the checker compute a value
    aleth fill  FILE --hole H --with EXPR --expect-hash H [--dry-run]   propose a value
    aleth repair FILE --code C --at L:C --with R --expect-hash H        apply an offered repair
    aleth run   FILE FUNCTION [ARG…]       run a program that has been proved safe
    aleth fmt   FILE [--check]             rewrite in canonical notation
    aleth emit  FILE [--lang python|torch] [--output PATH]   code for a program that says `done`

Every command prints one JSON document.  The exit status is that of the report it
prints: 0 done, 3 holes remain, 2 errors.  It is 1 when nothing was reported because
the command was refused (a stale hash, an unknown hole, a value the kernel rejected).
"""
import argparse
import json
import sys
from typing import List, Optional

from aleth import VERSION, emit as Em, helpers as H
from aleth import kernel as K
from aleth import syntax as Sx

EXIT = {'done': 0, 'goals': 3, 'errors': 2}



def emit(obj: dict) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def tool_error(code: str, message: str) -> int:
    emit({'state': 'refused', 'code': code, 'message': message})
    return 1


def cmd_check(args) -> int:
    src = H.read(args.file)
    digest = H.digest(src)
    report = K.check_source(src)
    out = report.to_dict(args.file, digest)
    attempts, same = (1, False) if args.no_memory else H.remember(args.file, digest, report.state)
    out['attempts'] = attempts
    out['unchanged'] = same
    if same:
        out['diagnostics'].append({
            'code': 'I-UNCHANGED', 'symbol': None, 'at': None,
            'message': 'This file was already checked in exactly this form (attempt %d), so nothing above is new. '
                       'It will not change until the file does: act on a repair or a goal.' % attempts})
    emit(out)
    return EXIT[out['state']]


def cmd_goal(args) -> int:
    src = H.read(args.file)
    digest = H.expect(src, args.expect_hash)
    report = K.check_source(src)
    goal = next((g for g in report.goals if g.name == args.hole), None)
    if goal is None:
        return tool_error('E-HOLE', 'there is no open hole `?%s`' % args.hole)
    out = goal.to_dict()
    out.update({'state': report.state, 'file': args.file, 'hash': digest})
    emit(out)
    return EXIT[report.state]


def cmd_fill(args) -> int:
    out = H.fill(args.file, args.hole, args.expr, args.expect_hash, apply=not args.dry_run)
    emit(out)
    return 1 if out['state'] == 'refused' else EXIT[out['state']]


def cmd_calc(args) -> int:
    out = H.calc(args.file, args.hole, args.expect_hash, apply=args.apply)
    emit(out)
    return EXIT[out['state']] if out.get('applied') else 1


def cmd_repair(args) -> int:
    out = H.repair(args.file, args.code, args.at, args.repair, args.expect_hash)
    emit(out)
    return EXIT[out['state']]


def cmd_run(args) -> int:
    out = H.run_file(args.file, args.function, args.arguments)
    emit(out)
    return 0 if out['state'] == 'ran' else 1


def cmd_emit(args) -> int:
    out = H.emit_file(args.file, args.lang, args.output)
    emit(out)
    return 0 if out['state'] == 'emitted' else EXIT[out['state']]


def cmd_fmt(args) -> int:
    src = H.read(args.file)
    try:
        text = Sx.canonicalize(src)
    except Sx.LexError as err:
        return tool_error('E-PARSE', 'the program cannot be read: %s' % err)
    if text == src:
        emit({'state': 'done', 'file': args.file, 'canonical': True, 'changed': False, 'hash': H.digest(src)})
        return 0
    if args.check:
        emit({'state': 'errors', 'file': args.file, 'canonical': False, 'changed': False,
             'message': 'not in canonical notation; run `aleth fmt %s`' % args.file})
        return 2
    H.write(args.file, text)
    emit({'state': 'done', 'file': args.file, 'canonical': True, 'changed': True, 'hash': H.digest(text)})
    return 0


def build() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='aleth', description='A checker for math-shaped programs with branch conditions.')
    ap.add_argument('--version', action='version', version='aleth ' + VERSION)
    sub = ap.add_subparsers(dest='command', required=True)

    p = sub.add_parser('check', help='check a program and report its state')
    p.add_argument('file')
    p.add_argument('--no-memory', action='store_true', help='do not record this check for the loop memory')
    p.set_defaults(run=cmd_check)

    p = sub.add_parser('goal', help='show one hole and everything known at it')
    p.add_argument('file')
    p.add_argument('--hole', required=True)
    p.add_argument('--expect-hash', required=True, help='hash from the report you last read')
    p.set_defaults(run=cmd_goal)

    p = sub.add_parser('fill', help='propose an expression for a hole (checked before it is written)')
    p.add_argument('file')
    p.add_argument('--hole', required=True)
    p.add_argument('--with', dest='expr', required=True, help='the expression, as source text')
    p.add_argument('--expect-hash', required=True)
    p.add_argument('--dry-run', action='store_true', help='report whether it would be accepted, without writing')
    p.set_defaults(run=cmd_fill)

    p = sub.add_parser('calc', help='let the checker compute a value for a hole')
    p.add_argument('file')
    p.add_argument('--hole', required=True)
    p.add_argument('--expect-hash', required=True)
    p.add_argument('--apply', action='store_true', help='write the value that is found')
    p.set_defaults(run=cmd_calc)

    p = sub.add_parser('repair', help='apply a repair the checker offered')
    p.add_argument('file')
    p.add_argument('--code', required=True, help='diagnostic code, for example E-COND')
    p.add_argument('--at', required=True, help='LINE:COLUMN as printed in the diagnostic')
    p.add_argument('--with', dest='repair', required=True, help='repair id, for example r2')
    p.add_argument('--expect-hash', required=True)
    p.set_defaults(run=cmd_repair)

    p = sub.add_parser('run', help='run a program that has no errors and no holes')
    p.add_argument('file')
    p.add_argument('function')
    p.add_argument('arguments', nargs='*', default=[])
    p.set_defaults(run=cmd_run)

    p = sub.add_parser('emit', help='generate Python or PyTorch code for a program that has been proved')
    p.add_argument('file')
    p.add_argument('--lang', choices=list(Em.LANGS), default='python', help='the backend (default: python)')
    p.add_argument('--output', help='write the code to this file instead of printing it in the report')
    p.set_defaults(run=cmd_emit)

    p = sub.add_parser('fmt', help='rewrite a program in canonical notation')
    p.add_argument('file')
    p.add_argument('--check', action='store_true', help='report whether it is canonical, without writing')
    p.set_defaults(run=cmd_fmt)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    sys.setrecursionlimit(20000)
    args = build().parse_args(argv)
    try:
        return args.run(args)
    except H.Refused as refused:
        return tool_error(refused.code, refused.message)
    except OSError as err:
        return tool_error('E-FILE', str(err))
    except Exception as err:  # noqa: BLE001  a report, never a stack trace, for whatever else went wrong
        return tool_error('E-INTERNAL', 'the tool failed on this command: %s: %s' % (type(err).__name__, err))


if __name__ == '__main__':
    sys.exit(main())
