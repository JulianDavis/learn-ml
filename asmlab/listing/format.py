"""Turn a disassembled function into the text a model reads.

How a listing is written changes how many tokens it costs and how easy it is
to read. Style holds the choices; Module 2 measures them and picks one.

Instructions come in as (offset, text) pairs, where text is one normalised
instruction such as "bgt.n +0x4a" or "add.w r1, r5, #2147483648". A branch
to another place in the same function is written "+0x<offset>".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_IMMEDIATE = re.compile(r"#(-?)(\d+)(?![\d.xe])")
_WIDTH = re.compile(r"^(\S+?)\.[nw](?=\s|$)")
_SELF_REF = re.compile(r"(?<![\w>.])\+0x([0-9a-f]+)\b")


@dataclass(frozen=True)
class Style:
    immediates: str = "dec"  # "dec": #308        "hex": #0x134
    width_suffix: bool = True  # True: bgt.n       False: bgt
    branches: str = "offset"  # "offset": +0x4a   "label": L3, with "L3:" lines
    addresses: bool = False  # True: prefix every instruction with its offset

    def __post_init__(self) -> None:
        assert self.immediates in ("dec", "hex")
        assert self.branches in ("offset", "label")


DEFAULT = Style()

# The variants Module 2 compares. Each changes one thing from the default.
VARIANTS = {
    "default": DEFAULT,
    "hex immediates": Style(immediates="hex"),
    "no width suffix": Style(width_suffix=False),
    "branch labels": Style(branches="label"),
    "with addresses": Style(addresses=True),
}


def format_function(
    name: str, label: str, insns: list[tuple[int, str]], style: Style = DEFAULT
) -> str:
    """One function as text: a header line, then one instruction per line."""
    labels: dict[int, str] = {}
    if style.branches == "label":
        offsets = {off for off, _ in insns}
        targets = sorted(
            {int(m.group(1), 16) for _, text in insns for m in _SELF_REF.finditer(text)} & offsets
        )
        labels = {off: f"L{i}" for i, off in enumerate(targets)}

    def to_label(match: re.Match) -> str:
        return labels.get(int(match.group(1), 16), match.group(0))

    lines = [f"{name}: @ {label}"]
    for off, text in insns:
        if labels:
            if off in labels:
                lines.append(f"{labels[off]}:")
            text = _SELF_REF.sub(to_label, text)
        if style.immediates == "hex":
            text = _IMMEDIATE.sub(lambda m: f"#{m.group(1)}0x{int(m.group(2)):x}", text)
        if not style.width_suffix:
            text = _WIDTH.sub(r"\1", text)
        if style.addresses:
            text = f"{off:x}: {text}"
        lines.append(text)
    return "\n".join(lines) + "\n"


def count_instructions(insns: list[tuple[int, str]]) -> int:
    """Instructions only: literal-pool data lines (.word and friends) excluded."""
    return sum(1 for _, text in insns if not text.startswith("."))
