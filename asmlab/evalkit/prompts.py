"""Prompt templates, versioned. A score belongs to a prompt version: change a
template and the old scores are no longer comparable, so add a new version
instead of editing one.

Answers are parsed strictly. An answer that does not parse is wrong, and is
counted separately as a parse failure.
"""

from __future__ import annotations

import re

VERDICTS = ("EQUIVALENT", "DIFFERENT")  # the first is the positive class
CURRENT = {"t1": "t1-v1", "t2": "t2-v1"}

_T1_V1 = """\
Below are two ARM assembly listings, A and B. Each is one complete function, compiled for 32-bit ARM.

Decide whether the two functions are equivalent: whether, for every possible set of arguments, both return the same value. The listings may come from different compilers and optimisation levels, so equivalent functions can look very different, and different functions can look alike.

Listing A:
{a}
Listing B:
{b}
Answer with exactly one word, EQUIVALENT or DIFFERENT."""

_T2_V1 = """\
Below is an ARM assembly listing of one complete function, compiled for 32-bit ARM, and the arguments it is called with. Arguments are passed in r0 to r3 and the result is returned in r0.

Listing:
{asm}
Arguments:
{args}

What value does the function return? Answer with the return value as {kind} 32-bit decimal integer and nothing else."""

TEMPLATES = {"t1-v1": _T1_V1, "t2-v1": _T2_V1}


def render_args(args: list[dict]) -> str:
    """Arguments of a T2 item as register assignments."""
    lines, reg = [], 0
    for arg in args:
        if arg["kind"] == "b":
            data = bytes.fromhex(arg["value"])
            listed = ", ".join(f"0x{b:02x}" for b in data) or "nothing"
            lines.append(f"r{reg} = address of {len(data)} bytes: {listed}")
            lines.append(f"r{reg + 1} = {len(data)}")
            reg += 2
        else:
            v = arg["value"]
            lines.append(f"r{reg} = {v}" + (f" (0x{v:x})" if v >= 256 else ""))
            reg += 1
    return "\n".join(lines)


def render(task: str, item: dict, input_format: str = "asm", version: str | None = None) -> str:
    """The user message for one item."""
    template = TEMPLATES[version or CURRENT[task]]
    if task == "t1":
        return template.format(a=item["a"][input_format], b=item["b"][input_format])
    return template.format(
        asm=item[input_format], args=render_args(item["args"]),
        kind="a signed" if item["signed"] else "an unsigned",
    )


_INT = re.compile(r"-?\d+")


def parse_int(text: str) -> int | None:
    """The integer in a T2 answer, or None if the answer is anything else."""
    text = text.strip()
    return int(text) if _INT.fullmatch(text) else None
