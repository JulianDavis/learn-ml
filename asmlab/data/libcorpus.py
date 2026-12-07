"""Build a plain-text assembly corpus from the toolchain's own libraries.

The ARM cross toolchain ships newlib's libc and libm prebuilt for many
instruction-set variants. Disassembling them gives megabytes of real
compiler output with no downloads. This is the "Tier B" corpus of PLAN.md
section 7: good for language modelling, not for anything needing ground truth.

    ./lab python -m asmlab.data.libcorpus

Output, under ~/asm-lab-data/data/libcorpus/:
    train.txt, val.txt   one function after another, blank line between
    meta.json            sizes and sources

Each function looks like:

    memchr: @ thumb/v7e-m
    and.w r1, r1, #255
    cmp r2, #16
    blt.n +0x5a
    ...

Train and validation are split by function name, so every variant of a
function lands on the same side.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from asmlab import paths
from asmlab.listing import objdump
from asmlab.listing.format import DEFAULT, Style, format_function

NEWLIB = Path("/usr/lib/arm-none-eabi/newlib")
# Three instruction sets that look different on the page: Thumb-2, Thumb-1
# only, and A32. The label is what appears in the corpus.
VARIANTS = {
    "thumb/v7e-m": "thumb/v7e-m/nofp",
    "thumb/v6-m": "thumb/v6-m/nofp",
    "arm/v5te": "arm/v5te/softfp",
}
LIBRARIES = ("libc.a", "libm.a")
VAL_FRACTION = 0.1


@dataclass(frozen=True)
class Function:
    name: str
    label: str  # instruction-set label, e.g. "thumb/v7e-m"
    insns: tuple[tuple[int, str], ...]  # (offset from function start, text)

    @property
    def split(self) -> str:
        return "val" if is_val(self.name) else "train"

    def text(self, style: Style = DEFAULT) -> str:
        return format_function(self.name, self.label, list(self.insns), style)


def disassemble_archive(archive: Path, label: str) -> Iterator[Function]:
    """Yield every function in a static library."""
    for name, insns in objdump.disassemble_archive(archive):
        yield Function(name, label, insns)


def is_val(name: str) -> bool:
    digest = hashlib.sha1(name.encode()).digest()
    return digest[0] < 256 * VAL_FRACTION


def iter_functions() -> Iterator[Function]:
    """Every distinct function in the corpus, in a fixed order."""
    seen: set[str] = set()
    for label, subdir in VARIANTS.items():
        for lib in LIBRARIES:
            archive = NEWLIB / subdir / lib
            if not archive.exists():
                raise FileNotFoundError(f"{archive} (is libnewlib-arm-none-eabi installed?)")
            for fn in disassemble_archive(archive, label):
                key = hashlib.sha1(fn.text().encode()).hexdigest()
                if key in seen:  # identical code under the same label
                    continue
                seen.add(key)
                yield fn


def build(out_dir: Path | None = None) -> dict:
    out_dir = out_dir or paths.data_dir("libcorpus")
    counts = {"train": 0, "val": 0}
    with open(out_dir / "train.txt", "w") as train, open(out_dir / "val.txt", "w") as val:
        for fn in iter_functions():
            (val if fn.split == "val" else train).write(fn.text() + "\n")
            counts[fn.split] += 1
    meta = {
        "functions": counts,
        "bytes": {s: (out_dir / f"{s}.txt").stat().st_size for s in ("train", "val")},
        "sources": [str(NEWLIB / d / lib) for d in VARIANTS.values() for lib in LIBRARIES],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
