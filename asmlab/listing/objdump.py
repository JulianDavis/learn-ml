"""Read objdump's disassembly into normalised instructions.

One normal form for every listing in the project, whether it comes from a
library archive (asmlab/data/libcorpus.py) or from a function we compiled
ourselves:

- no addresses: a branch inside the function is written "+0x<offset>";
- a call to another function is written with that function's name;
- objdump's trailing comments are dropped;
- literal-pool data appears as ".word 0x..." lines where the compiler put it.

Each instruction is an (offset from the function start, text) pair. Turning
those into the text a model reads is asmlab/listing/format.py.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

_HEADER = re.compile(r"^([0-9a-f]+) <(.+)>:$")
_INSN = re.compile(r"^\s*([0-9a-f]+):\t(.*)$")
_COMMENT = re.compile(r"\s+[@;]\s.*$")
_SYMREF = re.compile(r"[0-9a-f]+ <([^>]+)>")

Insns = tuple[tuple[int, str], ...]


def _rewrite_ref(match: re.Match, current: str) -> str:
    """'4a <f+0x4a>' -> '+0x4a' inside f; '0 <memset>' -> 'memset'."""
    name, sep, offset = match.group(1).rpartition("+0x")
    if not sep:
        name, offset = match.group(1), None
    if name == current:
        return f"+0x{offset}" if offset else "+0x0"
    return f"{name}+0x{offset}" if offset else name


def parse(lines: Iterable[str]) -> Iterator[tuple[str, Insns]]:
    """Yield (function name, instructions) for each function in objdump -d output."""
    name, start, insns = None, 0, []
    for raw in lines:
        raw = raw.rstrip("\n")
        header = _HEADER.match(raw)
        if header:
            if name and insns:
                yield name, tuple(insns)
            start, name, insns = int(header.group(1), 16), header.group(2), []
            continue
        insn = _INSN.match(raw)
        if insn and name:
            text = _COMMENT.sub("", insn.group(2))
            text = _SYMREF.sub(lambda m: _rewrite_ref(m, name), text)
            insns.append((int(insn.group(1), 16) - start, " ".join(text.split())))
    if name and insns:
        yield name, tuple(insns)


def disassemble_archive(archive: Path) -> Iterator[tuple[str, Insns]]:
    """Every function in a static library or object file."""
    proc = subprocess.Popen(
        ["arm-none-eabi-objdump", "-d", "--no-show-raw-insn", str(archive)],
        stdout=subprocess.PIPE, text=True, errors="replace",
    )
    yield from parse(proc.stdout)
    if proc.wait() != 0:
        raise RuntimeError(f"objdump failed on {archive}")


def disassemble_function(elf: Path, name: str) -> Insns:
    """One function from a linked ELF."""
    proc = subprocess.run(
        ["arm-none-eabi-objdump", "-d", "--no-show-raw-insn", f"--disassemble={name}", str(elf)],
        capture_output=True, text=True, errors="replace", check=True,
    )
    for found, insns in parse(proc.stdout.splitlines()):
        if found == name:
            return insns
    raise KeyError(f"{name} not found in {elf}")
