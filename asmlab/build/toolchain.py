"""Compile C source for the 32-bit ARM targets, and natively for cross-checks.

Each target build produces a small statically linked ELF at a fixed address,
so the emulator can load it without doing relocations. newlib and libgcc are
linked in, which resolves compiler helper calls such as __aeabi_uidiv.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

LOAD_ADDRESS = 0x10000

COMPILERS = ("gcc", "clang")
OPT_LEVELS = ("O0", "O1", "O2", "Os", "O3")

# Instruction sets. "thumb" is Thumb-2 for Cortex-M4; "arm" is A32 on ARMv7-A.
ISA_FLAGS = {
    "thumb": ["-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=soft"],
    "arm": ["-march=armv7-a", "-marm", "-mfloat-abi=soft"],
}

COMMON_CFLAGS = ["-std=c11", "-ffreestanding", "-fno-pic", "-Wall"]


class BuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class BuildConfig:
    isa: str  # "thumb" or "arm"
    compiler: str  # "gcc" or "clang"
    opt: str  # "O0", "O1", "O2", "Os", "O3"

    def __post_init__(self) -> None:
        if self.isa not in ISA_FLAGS:
            raise ValueError(f"unknown isa {self.isa!r}")
        if self.compiler not in COMPILERS:
            raise ValueError(f"unknown compiler {self.compiler!r}")
        if self.opt not in OPT_LEVELS:
            raise ValueError(f"unknown optimisation level {self.opt!r}")

    @property
    def name(self) -> str:
        return f"{self.isa}-{self.compiler}-{self.opt}"

    @property
    def mclass(self) -> bool:
        """True when the code targets an M-profile core."""
        return self.isa == "thumb"


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise BuildError(f"{' '.join(cmd)}\n{proc.stderr}")


def build(src: Path, cfg: BuildConfig, out_dir: Path) -> Path:
    """Compile and link `src` for `cfg`. Returns the path of the ELF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    obj = out_dir / f"{src.stem}.{cfg.name}.o"
    elf = out_dir / f"{src.stem}.{cfg.name}.elf"
    isa = ISA_FLAGS[cfg.isa]

    if cfg.compiler == "gcc":
        cc = ["arm-none-eabi-gcc"]
    else:
        cc = ["clang", "--target=arm-none-eabi"]
    _run([*cc, *isa, *COMMON_CFLAGS, f"-{cfg.opt}", "-c", str(src), "-o", str(obj)])

    # GCC drives the link for both compilers so the right libgcc is picked.
    _run([
        "arm-none-eabi-gcc", *isa, "-nostartfiles",
        f"-Wl,-Ttext={LOAD_ADDRESS:#x}", f"-Wl,-e,{LOAD_ADDRESS:#x}",
        "-Wl,--build-id=none",
        str(obj), "-o", str(elf),
    ])
    return elf


def build_native(src: Path, out_dir: Path) -> Path:
    """Compile `src` as a host shared library, for differential testing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = out_dir / f"{src.stem}.native.so"
    _run(["gcc", "-std=c11", "-O1", "-shared", "-fPIC", str(src), "-o", str(lib)])
    return lib
