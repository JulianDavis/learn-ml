"""Prompt templates, versioned. A score belongs to a prompt version: change a
template and the old scores are no longer comparable, so add a new version
instead of editing one.

A function can be shown to a model in three input formats:

    asm     an ARM assembly listing
    decomp  C code from the Ghidra decompiler
    both    the listing followed by the decompiler's C code

Each (task, format) pair has its own template and its own version name.

Answers are parsed strictly. An answer that does not parse is wrong, and is
counted separately as a parse failure.
"""

from __future__ import annotations

import re

VERDICTS = ("EQUIVALENT", "DIFFERENT")  # the first is the positive class
FORMATS = ("asm", "decomp", "both")
CURRENT = {
    ("t1", "asm"): "t1-v1", ("t1", "decomp"): "t1-decomp-v1", ("t1", "both"): "t1-both-v1",
    ("t2", "asm"): "t2-v1", ("t2", "decomp"): "t2-decomp-v1", ("t2", "both"): "t2-both-v1",
}

_T1_RULE = (
    "Decide whether the two functions are equivalent: whether, for every possible set of "
    "arguments, both return the same value. {caveat}\n\n"
    "{a_title}:\n{a}\n{b_title}:\n{b}\n"
    "Answer with exactly one word, EQUIVALENT or DIFFERENT."
)
_COMPILERS = ("The {things} may come from different compilers and optimisation levels, so equivalent "
              "functions can look very different, and different functions can look alike.")

_T1 = {
    "asm": ("Below are two ARM assembly listings, A and B. Each is one complete function, "
            "compiled for 32-bit ARM.\n\n" + _T1_RULE),
    "decomp": ("Below are two functions, A and B, as C code produced by the Ghidra decompiler "
               "from 32-bit ARM machine code.\n\n" + _T1_RULE),
    "both": ("Below are two functions, A and B, compiled for 32-bit ARM. Each is shown twice: as an "
             "assembly listing, and as C code produced by the Ghidra decompiler from the same "
             "machine code.\n\n" + _T1_RULE),
}

_T2_TAIL = ("\nArguments:\n{args}\n\n"
            "What value does the function return? Answer with the return value as {kind} "
            "32-bit decimal integer and nothing else.")

_T2 = {
    "asm": ("Below is an ARM assembly listing of one complete function, compiled for 32-bit ARM, "
            "and the arguments it is called with. Arguments are passed in r0 to r3 and the result "
            "is returned in r0.\n\nListing:\n{body}" + _T2_TAIL),
    "decomp": ("Below is one function, as C code produced by the Ghidra decompiler from 32-bit ARM "
               "machine code, and the arguments it is called with.\n\nFunction:\n{body}" + _T2_TAIL),
    "both": ("Below is one function, compiled for 32-bit ARM, and the arguments it is called with. "
             "The function is shown twice: as an assembly listing, and as C code produced by the "
             "Ghidra decompiler from the same machine code. Arguments are passed in r0 to r3 "
             "(param_1 to param_4) and the result is returned in r0.\n\nFunction:\n{body}" + _T2_TAIL),
}


def _body(side: dict, input_format: str) -> str:
    """One function in the requested format. Always ends with a newline."""
    if input_format == "asm":
        return side["asm"]
    if input_format == "decomp":
        return side["decomp"]
    return f"{side['asm']}\nDecompiled:\n{side['decomp']}"


def render_args(args: list[dict], input_format: str = "asm") -> str:
    """Arguments of a T2 item, named the way the format names them."""

    def name(i: int) -> str:
        if input_format == "asm":
            return f"r{i}"
        if input_format == "decomp":
            return f"param_{i + 1}"
        return f"r{i} (param_{i + 1})"

    lines, reg = [], 0
    for arg in args:
        if arg["kind"] == "b":
            data = bytes.fromhex(arg["value"])
            listed = ", ".join(f"0x{b:02x}" for b in data) or "nothing"
            lines.append(f"{name(reg)} = address of {len(data)} bytes: {listed}")
            lines.append(f"{name(reg + 1)} = {len(data)}")
            reg += 2
        else:
            v = arg["value"]
            lines.append(f"{name(reg)} = {v}" + (f" (0x{v:x})" if v >= 256 else ""))
            reg += 1
    return "\n".join(lines)


def render(task: str, item: dict, input_format: str = "asm") -> str:
    """The user message for one item."""
    if task == "t1":
        things = {"asm": "listings", "decomp": "functions", "both": "functions"}[input_format]
        title = "Listing" if input_format == "asm" else "Function"
        return _T1[input_format].format(
            caveat=_COMPILERS.format(things=things),
            a_title=f"{title} A", a=_body(item["a"], input_format),
            b_title=f"{title} B", b=_body(item["b"], input_format),
        )
    return _T2[input_format].format(
        body=_body(item, input_format), args=render_args(item["args"], input_format),
        kind="a signed" if item["signed"] else "an unsigned",
    )


_INT = re.compile(r"-?\d+")


def parse_int(text: str) -> int | None:
    """The integer in a T2 answer, or None if the answer is anything else."""
    text = text.strip()
    return int(text) if _INT.fullmatch(text) else None
