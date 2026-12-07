"""Run a single function from a linked ARM ELF under Unicorn.

Scope: integer and byte-buffer arguments (AAPCS, r0-r3 then the stack) and a
32-bit integer result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from elftools.elf.elffile import ELFFile
from unicorn import (
    UC_ARCH_ARM,
    UC_MODE_ARM,
    UC_MODE_MCLASS,
    UC_MODE_THUMB,
    UC_PROT_ALL,
    Uc,
    UcError,
)
from unicorn.arm_const import (
    UC_ARM_REG_LR,
    UC_ARM_REG_PC,
    UC_ARM_REG_R0,
    UC_ARM_REG_R1,
    UC_ARM_REG_R2,
    UC_ARM_REG_R3,
    UC_ARM_REG_SP,
)

PAGE = 0x1000
STACK_BASE = 0x20000000
STACK_SIZE = 0x100000
HEAP_BASE = 0x30000000  # buffer arguments live at the end of this region
HEAP_SIZE = 0x10000
SENTINEL = 0x00F00000  # return address; reaching it means the call returned
ARG_REGS = (UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3)
MASK32 = 0xFFFFFFFF


class EmuError(RuntimeError):
    """The function faulted (bad memory access, invalid instruction)."""


class EmuTimeout(EmuError):
    """The function did not return within the instruction limit."""


@dataclass(frozen=True)
class Symbol:
    name: str
    value: int  # bit 0 set means Thumb
    size: int

    @property
    def thumb(self) -> bool:
        return bool(self.value & 1)

    @property
    def address(self) -> int:
        return self.value & ~1


class Image:
    """Loadable segments and function symbols of a linked ELF."""

    def __init__(self, elf_path: Path) -> None:
        self.path = Path(elf_path)
        self.segments: list[tuple[int, bytes, int]] = []  # vaddr, data, memsz
        self.functions: dict[str, Symbol] = {}
        # ARM ELF mapping symbols, sorted: (address, "t" | "a" | "d") marks
        # where Thumb code, ARM code or data begins.
        self.mapping: list[tuple[int, str]] = []
        with open(self.path, "rb") as f:
            elf = ELFFile(f)
            for seg in elf.iter_segments():
                if seg["p_type"] == "PT_LOAD" and seg["p_memsz"] > 0:
                    self.segments.append((seg["p_vaddr"], seg.data(), seg["p_memsz"]))
            symtab = elf.get_section_by_name(".symtab")
            for sym in symtab.iter_symbols():
                if sym["st_info"]["type"] == "STT_FUNC":
                    self.functions[sym.name] = Symbol(sym.name, sym["st_value"], sym["st_size"])
                elif sym.name[:2] in ("$t", "$a", "$d") and sym.name[2:3] in ("", "."):
                    self.mapping.append((sym["st_value"], sym.name[1]))
        self.mapping.sort()

    def read(self, address: int, size: int) -> bytes:
        for vaddr, data, _ in self.segments:
            if vaddr <= address and address + size <= vaddr + len(data):
                return data[address - vaddr : address - vaddr + size]
        raise KeyError(f"{address:#x}+{size} is not inside a loaded segment")

    def code(self, name: str) -> bytes:
        sym = self.functions[name]
        return self.read(sym.address, sym.size)


def _map(uc: Uc, address: int, size: int) -> None:
    start = address & ~(PAGE - 1)
    end = (address + size + PAGE - 1) & ~(PAGE - 1)
    uc.mem_map(start, end - start, UC_PROT_ALL)


class Emulator:
    """Calls functions in an Image. Every call starts from a fresh machine."""

    def __init__(self, image: Image, mclass: bool) -> None:
        self.image = image
        self.mclass = mclass

    def _machine(self) -> Uc:
        mode = (UC_MODE_THUMB | UC_MODE_MCLASS) if self.mclass else UC_MODE_ARM
        uc = Uc(UC_ARCH_ARM, mode)
        lo = min(v for v, _, _ in self.image.segments)
        hi = max(v + m for v, _, m in self.image.segments)
        _map(uc, lo, hi - lo)
        for vaddr, data, _ in self.image.segments:
            uc.mem_write(vaddr, data)
        uc.mem_map(STACK_BASE, STACK_SIZE, UC_PROT_ALL)
        uc.mem_map(SENTINEL, PAGE, UC_PROT_ALL)
        return uc

    def call(self, name: str, *args: int | bytes, max_insns: int = 1_000_000) -> int:
        """Call `name`. Returns r0 as an unsigned int.

        An int argument is passed as is. A bytes argument is copied into
        memory and its address is passed; pass the length yourself as the
        next argument if the function takes one.

        Buffers are placed so that the last one ends exactly where mapped
        memory ends. A function that reads past the end of its buffer faults
        instead of quietly reading something.
        """
        sym = self.image.functions[name]
        uc = self._machine()

        values = []
        top = HEAP_BASE + HEAP_SIZE
        if any(isinstance(a, (bytes, bytearray)) for a in args):
            uc.mem_map(HEAP_BASE, HEAP_SIZE, UC_PROT_ALL)
        for a in reversed(args):
            if isinstance(a, (bytes, bytearray)):
                top -= len(a)
                if a:
                    uc.mem_write(top, bytes(a))
                values.append(top)
            else:
                values.append(a & MASK32)
        values.reverse()
        for reg, value in zip(ARG_REGS, values):
            uc.reg_write(reg, value)
        sp = STACK_BASE + STACK_SIZE - 0x100
        stack_args = values[4:]
        sp -= 4 * len(stack_args)
        sp &= ~7  # AAPCS: 8-byte alignment at a public interface
        for i, value in enumerate(stack_args):
            uc.mem_write(sp + 4 * i, value.to_bytes(4, "little"))
        uc.reg_write(UC_ARM_REG_SP, sp)
        uc.reg_write(UC_ARM_REG_LR, SENTINEL | (1 if sym.thumb else 0))

        try:
            uc.emu_start(sym.value, SENTINEL, count=max_insns)
        except UcError as e:
            pc = uc.reg_read(UC_ARM_REG_PC)
            raise EmuError(f"{name}: {e} at pc={pc:#x}") from e
        if uc.reg_read(UC_ARM_REG_PC) != SENTINEL:
            raise EmuTimeout(f"{name}: no return within {max_insns} instructions")
        return uc.reg_read(UC_ARM_REG_R0) & MASK32


def to_signed32(value: int) -> int:
    value &= MASK32
    return value - (1 << 32) if value & 0x80000000 else value
