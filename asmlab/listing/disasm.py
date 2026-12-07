"""Disassemble one function to text.

The text format here is a plain first version. Module 2 measures token
counts and decides the normalised format the model will actually see.
"""

from __future__ import annotations

from dataclasses import dataclass

from capstone import CS_ARCH_ARM, CS_MODE_ARM, CS_MODE_MCLASS, CS_MODE_THUMB, Cs

from asmlab.exec.emu import Image


@dataclass(frozen=True)
class Insn:
    offset: int  # from the start of the function
    raw: bytes
    mnemonic: str
    operands: str


def disassemble(image: Image, name: str, mclass: bool) -> list[Insn]:
    sym = image.functions[name]
    if sym.thumb:
        mode = CS_MODE_THUMB | (CS_MODE_MCLASS if mclass else 0)
    else:
        mode = CS_MODE_ARM
    md = Cs(CS_ARCH_ARM, mode)
    md.skipdata = True  # literal pools sit inside functions
    return [
        Insn(i.address - sym.address, bytes(i.bytes), i.mnemonic, i.op_str)
        for i in md.disasm(image.code(name), sym.address)
    ]


def format_listing(insns: list[Insn]) -> str:
    return "\n".join(f"+{i.offset:04x}: {i.mnemonic} {i.operands}".rstrip() for i in insns)
