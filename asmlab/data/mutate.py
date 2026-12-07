"""Small semantic variants of a C function, as in mutation testing.

Each variant changes exactly one token of the function body: an operator, a
comparison boundary, or a constant. Most variants compute something
different from the original; some do not (changing `i < n` to `i != n` in a
counting loop, say), and some introduce undefined behaviour. This module only
proposes variants. Whether one is usable is decided by running it
(asmlab/data/pilot.py).

Used to make the DIFFERENT pairs of the equivalence task: a pair of listings
whose sources differ in one token is a much harder test of reading the code
than a pair of unrelated functions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<char>'(?:\\.|[^'\\])')
  | (?P<num>0[xX][0-9a-fA-F]+[uUlL]*|\d+[uUlL]*)
  | (?P<id>[A-Za-z_]\w*)
  | (?P<op><<=|>>=|\+\+|--|&&|\|\||<<|>>|<=|>=|==|!=|\+=|-=|\*=|/=|%=|&=|\|=|\^=|->
          |[-+*/%&|^<>=!~?:;,.(){}\[\]])
    """,
    re.X,
)

# Replacement for each operator, by kind of variant.
OPERATOR = {
    "+": "-", "-": "+", "*": "+", "/": "%", "%": "/",
    "&": "|", "|": "&", "^": "&", "<<": ">>", ">>": "<<",
    "+=": "-=", "-=": "+=", "*=": "+=", "/=": "%=", "%=": "/=",
    "&=": "|=", "|=": "&=", "^=": "|=", "<<=": ">>=", ">>=": "<<=",
    "++": "--", "--": "++", "&&": "||", "||": "&&", "==": "!=", "!=": "==",
}
BOUNDARY = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}

# + - * & are also unary operators and declarators. They count as binary only
# when the token before them ends an expression.
_AMBIGUOUS = {"+", "-", "*", "&"}
_NOT_A_VALUE = {"return", "else", "sizeof", "const", "unsigned", "signed", "int", "char", "void"}

KINDS = ("operator", "boundary", "constant")


@dataclass(frozen=True)
class Variant:
    kind: str  # "operator", "boundary" or "constant"
    change: str  # human-readable, e.g. "line 4: < becomes <="
    source: str


def _tokens(source: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    while pos < len(source):
        m = _TOKEN.match(source, pos)
        if not m:
            raise ValueError(f"cannot tokenise at {source[pos:pos + 20]!r}")
        out.append((m.lastgroup, m.group(0)))
        pos = m.end()
    return out


def _ends_expression(kind: str, text: str) -> bool:
    if kind in ("num", "char"):
        return True
    if kind == "id":
        return text not in _NOT_A_VALUE and not text.endswith("_t")
    return text in (")", "]")


def _constants(text: str) -> list[str]:
    m = re.fullmatch(r"(0[xX])?([0-9a-fA-F]+?)([uUlL]*)", text)
    prefix, digits, suffix = m.group(1) or "", m.group(2), m.group(3)
    value = int(digits, 16 if prefix else 10)
    fmt = (lambda v: f"{prefix}{v:0{len(digits)}x}{suffix}") if prefix else (lambda v: f"{v}{suffix}")
    out = [fmt(value + 1)]
    if value >= 1:
        out.append(fmt(value - 1))
    return out


def variants(source: str) -> list[Variant]:
    """Every single-token variant of the function body in `source`."""
    toks = _tokens(source)
    texts = [t for _, t in toks]
    body = texts.index("{")
    out: list[Variant] = []
    prev: tuple[str, str] = ("op", "{")
    for i, (kind, text) in enumerate(toks):
        if kind == "ws":
            continue
        before, prev = prev, (kind, text)
        if i <= body:
            continue
        options: list[tuple[str, str]] = []
        if kind == "op":
            if text in _AMBIGUOUS and not _ends_expression(*before):
                continue
            if text in OPERATOR:
                options.append(("operator", OPERATOR[text]))
            if text in BOUNDARY:
                options.append(("boundary", BOUNDARY[text]))
        elif kind == "num":
            options += [("constant", c) for c in _constants(text)]
        line = "".join(texts[:i]).count("\n") + 1
        for vkind, new in options:
            changed = "".join(texts[:i] + [new] + texts[i + 1 :])
            out.append(Variant(vkind, f"line {line}: {text} becomes {new}", changed))
    return out
