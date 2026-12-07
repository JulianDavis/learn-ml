"""Disassemble one function from a linked ELF.

Uses the ELF mapping symbols ($t, $a, $d) to tell code from the literal
pools that compilers place inside functions, so pool data comes out as
".word" lines instead of nonsense instructions.

The text format here is a plain first version. Module 2 measures token
counts and decides the format the model will actually see.
"""

from __future__ import annotations

from dataclasses import dataclass

from capstone import CS_ARCH_ARM, CS_MODE_ARM, CS_MODE_MCLASS, CS_MODE_THUMB, Cs

from asmlab.exec.emu import Image


@dataclass(frozen=True)
class Insn:
    offset: int  # from the start of the function
    raw: bytes
    mnemonic: str  # ".word", ".short" or ".byte" for literal-pool data
    operands: str

    @property
    def is_data(self) -> bool:
        return self.mnemonic.startswith(".")


def _data(raw: bytes, offset: int) -> list[Insn]:
    out, i = [], 0
    for size, directive in ((4, ".word"), (2, ".short"), (1, ".byte")):
        while len(raw) - i >= size:
            chunk = raw[i : i + size]
            value = int.from_bytes(chunk, "little")
            out.append(Insn(offset + i, chunk, directive, f"0x{value:0{2 * size}x}"))
            i += size
    return out


def disassemble(image: Image, name: str, mclass: bool) -> list[Insn]:
    sym = image.functions[name]
    start, end = sym.address, sym.address + sym.size
    code = image.code(name)

    # Regions of the function, each "t" (Thumb), "a" (ARM) or "d" (data).
    kind = "t" if sym.thumb else "a"
    marks = [(start, kind)]
    for address, k in image.mapping:
        if address <= start:
            marks[0] = (start, k)
        elif address < end:
            marks.append((address, k))
    marks.append((end, ""))

    out: list[Insn] = []
    for (lo, k), (hi, _) in zip(marks, marks[1:]):
        chunk = code[lo - start : hi - start]
        if k == "d":
            out += _data(chunk, lo - start)
            continue
        mode = CS_MODE_ARM if k == "a" else CS_MODE_THUMB | (CS_MODE_MCLASS if mclass else 0)
        md = Cs(CS_ARCH_ARM, mode)
        md.skipdata = True
        out += [
            Insn(i.address - start, bytes(i.bytes), i.mnemonic, i.op_str)
            for i in md.disasm(chunk, lo)
        ]
    return out


def format_listing(insns: list[Insn]) -> str:
    return "\n".join(f"+{i.offset:04x}: {i.mnemonic} {i.operands}".rstrip() for i in insns)
