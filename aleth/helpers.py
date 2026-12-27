"""Everything around the kernel that is allowed to be wrong.

The hole filler, the repair generators and the loop memory only *propose*: a value for a
hole, a rewritten expression, a new clause.  Nothing is written into a program until the
kernel has re-checked the whole file with the proposal in place.  So a bug in this
module can be unhelpful, but it cannot let a wrong program through.

Every edit is anchored.  An agent passes the hash printed by the last report it read;
if the file changed in the meantime, the edit is refused instead of landing elsewhere.

Loop memory.  Each check is recorded per file.  Checking the very same text again adds
an informational diagnostic saying so, instead of silently printing the same errors as if
something had changed.
"""
import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

from aleth import emit as Em
from aleth import eval as E
from aleth import kernel as K
from aleth import solve as S
from aleth import syntax as Sx


ATOMS = (Sx.IntLit, Sx.RealLit, Sx.BoolLit, Sx.StrLit, Sx.Var, Sx.Hole, Sx.Ann, Sx.Index, Sx.VecLit)


class Refused(Exception):
    """The tool refused to act.  Nothing was written."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def digest(src: str) -> str:
    return 'sha256:' + hashlib.sha256(src.encode('utf-8')).hexdigest()[:16]


def read(path: str) -> str:
    with open(path, encoding='utf-8') as handle:
        return handle.read()


def write(path: str, src: str) -> None:
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(src)


# ------------------------------------------------------------------ positions


def offset(src: str, line: int, col: int) -> int:
    """Character offset of a (1-based) line and column."""
    pos = 0
    for _ in range(line - 1):
        nxt = src.find('\n', pos)
        if nxt < 0:
            raise Refused('E-ANCHOR', 'line %d does not exist' % line)
        pos = nxt + 1
    return pos + col - 1


def span_text(src: str, at: Dict[str, int]) -> Tuple[int, int]:
    return offset(src, at['line'], at['col']), offset(src, at['end_line'], at['end_col'])


def find_hole(src: str, name: str) -> Sx.Span:
    for decl in Sx.parse_program(src):
        exprs = [decl.body] if isinstance(decl, Sx.Clause) else []
        if isinstance(decl, Sx.Clause) and decl.guard is not None:
            exprs.append(decl.guard)
        for expr in exprs:
            for part in Sx.walk(expr):
                if isinstance(part, Sx.Hole) and part.name == name:
                    return part.span
    raise Refused('E-HOLE', 'there is no hole `?%s` in this file' % name)


def expect(src: str, seen: str) -> str:
    """Refuse unless the file is exactly what the agent last read."""
    current = digest(src)
    if seen != current:
        raise Refused('E-ANCHOR', 'the file changed since it was last checked (you saw %s, it is now %s). '
                                  'Run `aleth check` again and use the new hash.' % (seen, current))
    return current


# ------------------------------------------------------------------ fills


def with_fill(src: str, hole: str, expr_text: str) -> Tuple[str, int, int]:
    """The source with `?hole` replaced by the expression, plus the replaced range."""
    if not expr_text.strip():
        raise Refused('E-FILL', 'the replacement is empty')
    try:
        Sx.parse_expr(expr_text)
    except (Sx.ParseError, Sx.LexError) as err:
        raise Refused('E-FILL', 'the replacement cannot be read: %s' % err)
    span = find_hole(src, hole)
    # The replacement is written in canonical notation, and parenthesised only when it needs to be.
    parsed = Sx.parse_expr(expr_text)
    text = Sx.show(parsed) if isinstance(parsed, ATOMS) else '(' + Sx.show(parsed) + ')'
    return src[:span.start] + text + src[span.end:], span.start, span.start + len(text)


def blame(report: K.Report, start: int, end: int, hole: str) -> List[K.Diag]:
    """Errors located inside a replaced range: those are the replacement's own fault."""
    if any(g.name == hole for g in report.goals):
        return [K.Diag('E-HOLE', 'the replacement must not mention the hole `?%s` itself' % hole, None)]
    found = [d for d in report.errors if d.span is not None and start <= d.span.start and d.span.end <= end]
    for d in found:
        d.symbol = getattr(d, 'symbol', None)  # type: ignore[attr-defined]
    return found


def finish(path: str, report: K.Report, candidate: str, extra: dict, on_disk: Optional[str] = None) -> dict:
    """A report about `candidate`.  `hash` names the file as it is on disk (unchanged for a dry run),
    `result_hash` names the candidate; both are given so the next command can anchor on either."""
    # The diagnostics describe the candidate, so repair commands anchor on the candidate's hash.
    out = report.to_dict(path, digest(candidate))
    out['result_hash'] = digest(candidate)
    if on_disk is not None:
        out['hash'] = digest(on_disk)
    out.update(extra)
    return out


def fill(path: str, hole: str, expr_text: str, seen: str, apply: bool = True) -> dict:
    src = read(path)
    expect(src, seen)
    candidate, start, end = with_fill(src, hole, expr_text)
    report = K.check_source(candidate)
    faults = blame(report, start, end, hole)
    if faults:
        return {'state': 'refused', 'applied': False, 'written': False, 'hole': hole, 'with': expr_text.strip(),
                'message': 'the kernel rejected the replacement, so the file was not changed.',
                'diagnostics': [d.to_dict(getattr(d, 'symbol', None)) for d in faults]}
    if apply:
        write(path, candidate)
    return finish(path, report, candidate, {'applied': True, 'written': apply, 'hole': hole, 'with': Sx.show(Sx.parse_expr(expr_text))},
                   None if apply else src)


def poly_text(p: S.Poly) -> Optional[str]:
    """A polynomial as source text, or None if it mentions the solver's private variables."""
    terms = []
    for name, coef in sorted(p[0].items()):
        if name.startswith('$'):
            return None
        terms.append((coef, name if abs(coef) == 1 else '%d·%s' % (abs(coef), name)))
    if p[1] or not terms:
        terms.append((p[1], str(abs(p[1]))))
    text = ('−' if terms[0][0] < 0 else '') + terms[0][1]
    for coef, term in terms[1:]:
        text += (' − ' if coef < 0 else ' + ') + term
    return text


def candidates(goal: K.Goal, report: K.Report) -> List[str]:
    """Values worth trying for a hole, most promising first.  Only the kernel accepts one."""
    tau = goal.tau
    base = K.Checker.base(tau)
    avoid = Sx.program_names(report.decls) | set(goal.ctx.types)
    out: List[str] = []

    def add(text: Optional[str]) -> None:
        if text is not None and text not in out:
            out.append(text)

    if base is Sx.INT:
        if isinstance(tau, Sx.TyRefine):                       # a condition that fixes the value, like z = n + 1
            z = Sx.fresh(tau.name, avoid | Sx.free_vars(tau.pred))
            logic = K.Logic(report.consts, avoid, set(goal.ctx.types), goal.ctx.types, report.sigs)
            for c in K.conjuncts(Sx.subst(tau.pred, tau.name, K.named(z), avoid)):
                if not (isinstance(c, Sx.Bin) and c.op == '='):
                    continue
                try:
                    d = S.p_sub(logic.poly(c.left), logic.poly(c.right))
                except K.NotLogic:
                    continue
                coef = d[0].get(z)
                if coef in (1, -1):
                    rest = ({v: k for v, k in d[0].items() if v != z}, d[1])
                    add(poly_text(S.p_neg(rest) if coef == 1 else rest))
        for name, t in goal.ctx.types.items():
            if K.Checker.base(t) is Sx.INT:
                add(name)
        for k in ('0', '1', '−1'):
            add(k)
    elif base is Sx.REAL:
        for name, t in goal.ctx.types.items():
            if K.base(t) is Sx.REAL:
                add(name)
        for k in ('0.0', '1.0'):
            add(k)
    elif base is Sx.BOOL:
        for k in ('⊤', '⊥'):
            add(k)
        for name, t in goal.ctx.types.items():
            if K.Checker.base(t) is Sx.BOOL:
                add(name)
        for h in goal.ctx.hyps:
            text = Sx.show(h)
            add(text)
            add('¬' + ('(' + text + ')' if isinstance(h, Sx.Bin) else text))
    return out


def calc(path: str, hole: str, seen: str, apply: bool) -> dict:
    """Let the checker compute a value for a hole.  Each candidate is checked like any other fill."""
    src = read(path)
    expect(src, seen)
    report = K.check_source(src)
    goal = next((g for g in report.goals if g.name == hole), None)
    if goal is None:
        raise Refused('E-HOLE', 'there is no open hole `?%s`' % hole)
    tried: List[str] = []
    for text in candidates(goal, report):
        tried.append(text)
        candidate, start, end = with_fill(src, hole, text)
        fresh = K.check_source(candidate)
        if not blame(fresh, start, end, hole):
            if apply:
                write(path, candidate)
            return finish(path, fresh, candidate, {'applied': True, 'written': apply, 'hole': hole,
                                                   'candidate': text, 'tried': tried}, None if apply else src)
    return {'state': 'no-candidate', 'applied': False, 'written': False, 'file': path, 'hash': digest(src),
            'hole': hole, 'tried': tried, 'goal': goal.to_dict(),
            'message': 'the checker found no value it can prove correct for this hole. Propose one with `aleth fill`.'}


# ------------------------------------------------------------------ repairs


def repair(path: str, code: str, at: str, repair_id: str, seen: str) -> dict:
    """Apply a repair the checker offered for a diagnostic, then re-check the result."""
    src = read(path)
    expect(src, seen)
    try:
        line, col = (int(part) for part in at.split(':'))
    except ValueError:
        raise Refused('E-REPAIR', '`--at` must look like LINE:COLUMN, as printed in the diagnostic')
    report = K.check_source(src)
    diag = next((d for d in report.diags
                 if d.code == code and d.span is not None and (d.span.line, d.span.col) == (line, col)), None)
    if diag is None:
        raise Refused('E-REPAIR', 'there is no %s diagnostic at line %d, column %d' % (code, line, col))
    offered = next((r for r in diag.fields.get('repairs', []) if r['id'] == repair_id), None)
    if offered is None:
        raise Refused('E-REPAIR', 'that diagnostic offers no repair `%s`' % repair_id)
    if offered['kind'] == 'split':
        start, end = span_text(src, offered['on'])
        candidate = (src[:start] + 'if ' + offered['condition'] + ' then ' + src[start:end]
                     + ' else ?' + offered['new_hole'] + src[end:])
    elif offered['kind'] == 'catch_all':
        pos = offset(src, offered['after']['line'], offered['after']['col'])
        candidate = (src[:pos] + '\n' + ' '.join([offered['function']] + offered['params'])
                     + ' | ' + offered['guard'] + ' ≔ ?' + offered['new_hole'] + src[pos:])
    else:
        raise Refused('E-REPAIR', 'repair `%s` is advice, not an automatic edit. Make that change yourself '
                                  '(or with `aleth fill`) and check again.' % repair_id)
    write(path, candidate)
    return finish(path, K.check_source(candidate), candidate,
                  {'applied': True, 'written': True, 'repair': repair_id, 'for': {'code': code, 'at': at}})


# ------------------------------------------------------------------ loop memory


def remember(path: str, src_hash: str, state: str) -> Tuple[int, bool]:
    """Record this check.  Returns (attempt number, whether the text is unchanged since the last attempt)."""
    folder = os.path.join(os.path.dirname(os.path.abspath(path)), '.aleth')
    state_file = os.path.join(folder, 'state.json')
    data: Dict[str, dict] = {}
    if os.path.exists(state_file):
        try:
            with open(state_file, encoding='utf-8') as handle:
                data = json.load(handle)
        except ValueError:
            data = {}
    key = os.path.basename(path)
    record = data.get(key, {})
    same = record.get('hash') == src_hash and state != 'done'
    attempts = record.get('attempts', 0) + 1 if same else 1
    data[key] = {'hash': src_hash, 'attempts': attempts}
    os.makedirs(folder, exist_ok=True)
    with open(state_file, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
    return attempts, same


# ------------------------------------------------------------------ running


def literal(e: Sx.Expr) -> object:
    """The value of an argument written as a literal: an integer, a real, ⊤ ⊥, "text", or ⟨…⟩ of those."""
    if isinstance(e, Sx.IntLit):
        return e.n
    if isinstance(e, Sx.RealLit):
        return e.value
    if isinstance(e, Sx.BoolLit):
        return e.b
    if isinstance(e, Sx.StrLit):
        return e.s
    if isinstance(e, Sx.Un) and e.op == '−' and isinstance(literal(e.expr), (int, float)):
        return -literal(e.expr)
    if isinstance(e, Sx.VecLit):
        return [literal(x) for x in e.elems]
    raise ValueError('not a literal')


def parse_argument(text: str) -> object:
    try:
        return literal(Sx.parse_expr(text))
    except (ValueError, Sx.ParseError, Sx.LexError):
        return text                                         # a bare word is text, as before


def run_file(path: str, name: str, args: List[str]) -> dict:
    src = read(path)
    report = K.check_source(src)
    try:
        value, type_text = E.run(report, name, [parse_argument(a) for a in args])
    except E.Fault as fault:
        return {'state': 'refused', 'code': fault.code, 'message': fault.message, 'file': path, 'hash': digest(src)}
    # The JSON value carries the result; the `type` field says which Aleth type it has.
    return {'state': 'ran', 'file': path, 'hash': digest(src), 'function': name,
            'arguments': [parse_argument(a) for a in args], 'result': value, 'type': type_text}


# ------------------------------------------------------------------ code generation


def emit_file(path: str, lang: str, output: Optional[str], checked: bool = False) -> dict:
    """Python or PyTorch code for a program the kernel has accepted.  Anything else is refused, with
    the report that says why: code is generated only from a program with no errors and no holes.
    With `checked`, the code also asserts the conditions of every definition it reaches."""
    src = read(path)
    report = K.check_source(src)
    out: dict = {'file': path, 'hash': digest(src), 'lang': lang, 'checked': checked}
    if report.state != 'done':
        out.update(report.to_dict(path, digest(src)))
        out['emitted'] = False
        out['message'] = 'nothing is emitted: a program is translated only once its report says `done`.'
        return out
    try:
        code = Em.emit(report, lang, source=path, text=src, checked=checked, digest=digest(src))
    except Em.EmitError as err:
        raise Refused(err.code, err.message)
    if output is None:
        out.update({'state': 'emitted', 'emitted': True, 'code': code, 'lines': code.count('\n')})
    else:
        write(output, code)
        out.update({'state': 'emitted', 'emitted': True, 'output': output, 'lines': code.count('\n')})
    return out
