"""The equation sheet: what a program says, definition by definition.

Not part of the kernel.  `show` reads a program the kernel has checked and writes each
definition out as an equation, with what it needs, what it gives and what it takes on trust.
The equations are printed from the same parsed definitions the kernel checked, so what is
written out cannot differ from what was proved.  A bug here can misdescribe a program; it
cannot accept one.

One card per definition, in three spellings: JSON for an agent, Markdown for a reader, LaTeX
for a paper.  The LaTeX is core LaTeX: it needs no package.

The docstrings and the `--checked` builds of generated code are built from the same cards, so
an equation, its conditions and its implementation are always written from one place.
"""
from typing import Dict, List, Optional, Tuple

from aleth import kernel as K
from aleth import syntax as Sx

TEX_OPS = {
    '+': '+', '−': '-', '·': '\\cdot', '/': '/', 'mod': '\\bmod',
    '=': '=', '≠': '\\ne', '<': '<', '≤': '\\le', '>': '>', '≥': '\\ge',
    '∧': '\\land', '∨': '\\lor', '→': '\\to', '↔': '\\leftrightarrow',
}
TEX_BASES = {'ℤ': '\\mathbb{Z}', 'ℝ': '\\mathbb{R}', '𝔹': '\\mathbb{B}', '𝕊': '\\mathbb{S}'}
_TEX_SPECIAL = {'#': '\\#', '%': '\\%', '&': '\\&', '_': '\\_', '{': '\\{', '}': '\\}',
                '~': '\\textasciitilde{}', '^': '\\textasciicircum{}', '\\': '\\textbackslash{}',
                '$': '\\$', '"': "''"}


# ------------------------------------------------------------------ LaTeX


def tex_name(name: str) -> str:
    """A program name as LaTeX: set upright, and safe inside math mode."""
    s = ''.join("'" if c == '′' else _TEX_SPECIAL.get(c, c) for c in name)
    return ('\\mathrm{%s}' if s.isascii() else '\\textrm{%s}') % s


def tex(e: Sx.Expr, tight: bool = False) -> str:
    """An expression as LaTeX.  `tight` asks for parentheses around anything compound, so that
    it can be placed inside a larger expression without changing what it means."""
    s, atom = _tex(e)
    return s if atom or not tight else '\\left(%s\\right)' % s


def _tex(e: Sx.Expr) -> Tuple[str, bool]:
    """(LaTeX, whether it is written as one unit that needs no parentheses)."""
    if isinstance(e, Sx.IntLit):
        return str(e.n), True
    if isinstance(e, Sx.RealLit):
        return e.text, True
    if isinstance(e, Sx.BoolLit):
        return ('\\top' if e.b else '\\bot'), True
    if isinstance(e, Sx.StrLit):
        return '\\mathtt{%s}' % ''.join(_TEX_SPECIAL.get(c, c) for c in e.s), True
    if isinstance(e, Sx.Var):
        return tex_name(e.name), True
    if isinstance(e, Sx.Hole):
        return '\\mathtt{?%s}' % e.name.replace('′', "'"), True
    if isinstance(e, Sx.Ann):
        return '\\left(%s : %s\\right)' % (tex(e.expr, True), tex_type(e.type)), True
    if isinstance(e, Sx.VecLit):
        return '\\langle %s\\rangle' % ', '.join(tex(x, True) for x in e.elems), True
    if isinstance(e, Sx.Index):
        return '%s_{%s}' % (tex(e.vec), tex(e.idx)), True
    if isinstance(e, Sx.Un):
        if e.op == '¬':
            return '\\neg %s' % tex(e.expr, True), False
        if e.op == '#':
            return '\\# %s' % tex(e.expr, True), False
        return '-\\,%s' % tex(e.expr, True), False           # kept apart from a negative literal
    if isinstance(e, Sx.Bin):
        return '%s %s %s' % (tex(e.left, True), TEX_OPS[e.op], tex(e.right, True)), False
    if isinstance(e, Sx.App):
        return '%s(%s)' % (tex(e.head), ', '.join(tex(a, True) for a in e.args)), True
    if isinstance(e, Sx.If):
        rows = ['%s & \\mathsf{if}\\ %s \\\\' % (tex(b), tex(c)) for c, b in e.branches]
        rows.append('%s & \\mathsf{otherwise}' % tex(e.else_body))
        return '\\left\\{\\begin{array}{ll} %s \\end{array}\\right.' % ' '.join(rows), True
    if isinstance(e, Sx.Let):
        return '%s \\;\\mathsf{where}\\; %s = %s' % (tex(e.body), tex_name(e.name), tex(e.value)), False
    raise TypeError('unknown expression %r' % (e,))


def tex_type(t: Sx.Type) -> str:
    """A type as LaTeX."""
    if isinstance(t, Sx.TyBase):
        return TEX_BASES.get(t.name, tex_name(t.name))
    if isinstance(t, Sx.TyRefine):
        return '\\{%s : %s \\mid %s\\}' % (tex_name(t.name), tex_type(t.base), tex(t.pred))
    if isinstance(t, Sx.TyVec):
        length = tex(t.n) if isinstance(t.n, (Sx.Var, Sx.IntLit)) else '\\left(%s\\right)' % tex(t.n)
        return '\\mathrm{Vec}\\, %s\\, %s' % (length, tex_type(t.elem))
    if isinstance(t, Sx.TyFun):
        if t.param is None or t.param not in Sx.type_vars(t.rtype):
            left = tex_type(t.ptype)
        elif isinstance(t.ptype, Sx.TyRefine) and t.ptype.name == t.param:
            left = '\\left(%s : %s \\mid %s\\right)' % (tex_name(t.param), tex_type(t.ptype.base), tex(t.ptype.pred))
        else:
            left = '\\left(%s : %s\\right)' % (tex_name(t.param), tex_type(t.ptype))
        return '%s \\to %s' % (left, tex_type(t.rtype))
    raise TypeError('unknown type %r' % (t,))


# ------------------------------------------------------------------ cards


def file_decls(report: K.Report) -> List[Sx.Decl]:
    """The declarations of the file itself; the ones before them are the prelude's."""
    skip = len(K.prelude())
    return report.decls[skip:] if len(report.decls) > skip else list(report.decls)


def names(report: K.Report) -> List[str]:
    """What the file defines, in order: functions, constants and the primitives it declares."""
    out: List[str] = []
    for d in file_decls(report):
        n = getattr(d, 'name', None)
        if n is not None and n not in out:
            out.append(n)
    return out


def comment_above(lines: List[str], line: int) -> str:
    """The block of comment lines directly above 1-based `line`, without the `--`."""
    out: List[str] = []
    i = line - 2
    while i >= 0:
        text = lines[i].strip()
        if not text.startswith('--'):
            break
        out.append(text[2:].strip())
        i -= 1
    return '\n'.join(reversed(out))


def opening_comment(lines: List[str]) -> str:
    """The comment block a file opens with, if any."""
    out: List[str] = []
    for line in lines:
        if not line.strip().startswith('--'):
            break
        out.append(line.strip()[2:].strip())
    return '\n'.join(out)


def _part(name: Optional[str], tau: Sx.Type) -> dict:
    if isinstance(tau, Sx.TyRefine):
        return {'name': name, 'type': Sx.show_type(tau.base), 'condition': Sx.show(tau.pred)}
    return {'name': name, 'type': Sx.show_type(tau), 'condition': None}


def contract(tau: Optional[Sx.Type]) -> Tuple[List[dict], List[str], dict]:
    """(parameters, dimensions, result) of a type.  A condition on a parameter is what a caller
    must supply; a condition on the result is what the definition promises."""
    if tau is None:
        return [], [], {'name': None, 'type': None, 'condition': None}
    params, result = K.flatten(tau)
    cards = [_part(n, t) for n, t in params]
    lengths = K.length_vars(tau)
    gives = _part(result.name if isinstance(result, Sx.TyRefine) else None, result)
    return cards, [p['name'] for p in cards if p['name'] in lengths], gives


def _definitions(report: K.Report, name: str) -> List[Sx.Expr]:
    """The expressions that define `name`: the bodies and guards of its clauses, or its value."""
    if name in report.consts:
        return [report.consts[name]]
    out: List[Sx.Expr] = []
    for cl in report.functions.get(name, []):
        out.append(cl.body)
        if cl.guard is not None:
            out.append(cl.guard)
    return out


def relies(report: K.Report, name: str) -> Dict[str, List[str]]:
    """What a definition rests on.  `calls` are the definitions it uses directly; `trusts` is
    every primitive it rests on, through the definitions it calls; `assumed` are those whose
    contract this file declares itself, so the checker takes them on trust here."""
    calls, trusts, seen, stack = set(), set(), {name}, [name]
    while stack:
        current = stack.pop()
        for e in _definitions(report, current):
            for part in Sx.walk(e):
                if isinstance(part, Sx.Var):
                    n = part.name
                    if n in report.functions or n in report.consts:
                        if current == name:
                            calls.add(n)
                        if n not in seen:
                            seen.add(n)
                            stack.append(n)
                    elif n in report.prims:
                        trusts.add(n)
    return {'calls': sorted(calls), 'trusts': sorted(trusts),
            'assumed': sorted(trusts & set(report.declared))}


def tex_call(name: str, params: List[str]) -> str:
    """A definition's left-hand side as LaTeX."""
    if not params:
        return tex_name(name)
    return '%s(%s)' % (tex_name(name), ', '.join(tex_name(p) for p in params))


def _equation(cl: Sx.Clause) -> dict:
    latex = '%s = %s' % (tex_call(cl.name, cl.params), tex(cl.body))
    if cl.guard is not None:
        latex += ' \\quad \\mathsf{if}\\ %s' % tex(cl.guard)
    return {'text': Sx.show_decl(cl), 'guard': Sx.show(cl.guard) if cl.guard is not None else None,
            'body': Sx.show(cl.body), 'latex': latex, 'at': cl.span.as_dict()}


def card(report: K.Report, name: str, lines: Optional[List[str]] = None) -> dict:
    """One definition: its equation, what it needs, what it gives, and what it rests on."""
    decls = [d for d in file_decls(report) if getattr(d, 'name', None) == name]
    if not decls:
        raise KeyError(name)
    first, last = decls[0].span, decls[-1].span
    declared = any(isinstance(d, Sx.Prim) for d in decls)
    kind = 'primitive' if declared else 'constant' if name in report.consts else 'function'
    sig = next((d for d in decls if isinstance(d, (Sx.Sig, Sx.Prim))), None)
    tau = sig.type if sig is not None else report.sigs.get(name)
    params, dims, gives = contract(tau)
    clauses = [d for d in decls if isinstance(d, Sx.Clause)]
    for p, n in zip(params, clauses[0].params if clauses else []):
        if p['name'] is None:
            p['name'] = n
    lo, hi = first.line, last.end_line
    diagnostics = []
    for d in report.diags:
        owner = getattr(d, 'symbol', None)
        if owner == name or (owner is None and d.span is not None and lo <= d.span.line <= hi):
            diagnostics.append(d.to_dict(owner))
    out: dict = {
        'name': name,
        'kind': kind,
        'at': {'line': first.line, 'col': first.col, 'end_line': last.end_line, 'end_col': last.end_col},
        'comment': comment_above(lines, lo) if lines else '',
        'contract': Sx.show_type(tau) if tau is not None else None,
        'contract_latex': tex_type(tau) if tau is not None else None,
        'parameters': params,
        'dimensions': dims,
        'needs': [p['condition'] for p in params if p['condition'] is not None],
        'gives': gives,
        'equations': [_equation(cl) for cl in clauses],
        'goals': [g.name for g in report.goals if g.symbol == name],
        'diagnostics': diagnostics,
    }
    out.update(relies(report, name))
    if kind == 'primitive':
        out['trusted_here'] = True
    return out


def sheet(report: K.Report, path: Optional[str] = None, src: Optional[str] = None,
          digest: Optional[str] = None) -> dict:
    """Every definition of a checked program, in order, with the file's opening comment."""
    lines = src.split('\n') if src is not None else None
    out: dict = {'state': report.state}
    if path is not None:
        out['file'] = path
    if digest is not None:
        out['hash'] = digest
    out['definitions'] = [card(report, n, lines) for n in names(report)]
    if lines:
        out['about'] = opening_comment(lines)
    return out


def prelude() -> List[dict]:
    """The prelude's primitives as cards: a contract each, trusted by the kernel."""
    out = []
    for d in K.prelude():
        params, dims, gives = contract(d.type)
        out.append({'name': d.name, 'kind': 'primitive', 'contract': Sx.show_type(d.type),
                    'contract_latex': tex_type(d.type),
                    'parameters': params, 'dimensions': dims,
                    'needs': [p['condition'] for p in params if p['condition'] is not None], 'gives': gives})
    return out


def cards(report: K.Report, src: Optional[str] = None) -> Dict[str, dict]:
    """`name` → card, for the code generator."""
    lines = src.split('\n') if src is not None else None
    return {n: card(report, n, lines) for n in names(report)}


# ------------------------------------------------------------------ documents


def _spelled(part: dict) -> str:
    """`T : ℤ` — and, when there is one, the condition written after it."""
    text = '' if part['name'] is None else '%s : ' % part['name']
    text += part['type'] or ''
    return '`%s`' % text + ('' if part['condition'] is None else ', where `%s`' % part['condition'])


def _own(c: dict, doc: dict) -> str:
    """A definition's comment, unless it is the file's opening comment, which is already printed."""
    return '' if c['comment'] and c['comment'] == doc.get('about') else c['comment']


def _quote(text: str) -> List[str]:
    return ['> ' + line if line else '>' for line in text.split('\n')] if text else []


def _code(text: str) -> str:
    return '`%s`' % text.replace('|', '\\|')


def markdown(docs: List[dict], with_prelude: bool = False) -> str:
    """The sheets as one Markdown document."""
    out = ['# Reference', '',
           'Generated by `aleth show` from programs the kernel has checked. Edit a program, not this file.', '']
    if with_prelude:
        out += ['## The prelude', '', 'Each is a contract the kernel trusts and every backend implements.', '',
                '| Primitive | Contract | Needs | Gives |', '|---|---|---|---|']
        for c in prelude():
            gives = c['gives']['type'] or ''
            if c['gives']['condition'] is not None:
                gives += ', where `%s`' % c['gives']['condition']
            out.append('| `%s` | %s | %s | %s |' % (
                c['name'], _code(c['contract']),
                ', '.join(_code(n) for n in c['needs']) or '—', gives.replace('|', '\\|')))
        out.append('')
    for doc in docs:
        out += ['## %s' % doc.get('file', 'program'), ''] + _quote(doc.get('about', ''))
        if doc.get('about'):
            out.append('')
        for c in doc['definitions']:
            comment = _own(c, doc)
            out += ['### `%s`' % c['name'], ''] + _quote(comment)
            if comment:
                out.append('')
            for eq in c['equations']:
                out += ['$$', eq['latex'], '$$', '', '```aleth', eq['text'], '```', '']
            if c['kind'] == 'primitive':
                out += ['```aleth', 'prim %s : %s' % (c['name'], c['contract']), '```', '',
                        'A contract declared in this file. The checker trusts it; it is not proved here.']
            rows: List[Tuple[str, str]] = []
            if c['parameters']:
                rows.append(('parameters', ', '.join(_spelled(p) for p in c['parameters'])))
            if c['dimensions']:
                rows.append(('dimensions', ', '.join(_code(d) for d in c['dimensions'])))
            if c['needs']:
                rows.append(('needs', ', '.join(_code(n) for n in c['needs'])))
            if c['gives']['type'] is not None:
                rows.append(('gives', _spelled(c['gives'])))
            if c['calls']:
                rows.append(('calls', ', '.join(_code(n) for n in c['calls'])))
            if c['trusts']:
                rows.append(('trusts', ', '.join(_code(t) for t in c['trusts'])))
            if c['assumed']:
                rows.append(('assumed here', ', '.join(_code(t) for t in c['assumed'])))
            open_items = [d['code'] for d in c['diagnostics']] + ['?%s' % g for g in c['goals']]
            if open_items:
                rows.append(('not established', ', '.join(_code(m) for m in open_items)))
            out += ['- **%s:** %s' % row for row in rows]
            out += ['', '%s, line %d.' % (_code(c['name']), c['at']['line']), '']
    return '\n'.join(out).rstrip('\n') + '\n'


def latex(docs: List[dict], with_prelude: bool = False) -> str:
    """The sheets as LaTeX: core LaTeX only, so no package is needed."""
    out = ['% Written out by `aleth show`.  Core LaTeX only: no package is needed.']
    if with_prelude:
        out += ['', '% ---- the prelude: a contract each, trusted by the kernel']
        for c in prelude():
            out.append('\\mathrm{%s} : %s' % (c['name'], c['contract_latex']))
    for doc in docs:
        out += ['', '%% ---- %s' % doc.get('file', 'program')]
        out += ['% ' + line for line in doc.get('about', '').split('\n') if line]
        for c in doc['definitions']:
            out += ['', '%% %s, line %d' % (c['name'], c['at']['line'])]
            out += ['% ' + line for line in _own(c, doc).split('\n') if line]
            rows = [eq['latex'].replace(' = ', ' &= ', 1) for eq in c['equations']]
            if not rows and c['contract'] is not None:
                rows = ['\\mathrm{%s} &: %s' % (c['name'], c['contract_latex'])]
            if rows:
                out += ['\\begin{align*}', ' \\\\\n'.join(rows), '\\end{align*}']
    return '\n'.join(out) + '\n'
