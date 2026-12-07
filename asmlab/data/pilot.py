"""Build the pilot dataset: a small, fully checked set of items for the
equivalence task (T1) and the output-prediction task (T2) of PLAN.md section 6.

    ./lab python -m asmlab.data.pilot            build (about five minutes, all cores)
    ./lab python -m asmlab.data.pilot --items    remake the items only, no compiling
    ./lab python -m asmlab.data.pilot --decompile   add Ghidra decompiler text (decomp.jsonl)
    ./lab python -m asmlab.data.pilot --show 3   print three items of each task
    ./lab python -m asmlab.data.pilot --show 3 --format decomp   the same, as decompiler text

Pipeline, per source function in pilot_functions.c:

1. Compile it for all 20 build configurations (Thumb-2 and A32, GCC and
   Clang, five optimisation levels).
2. Run every build on the same test inputs under emulation, and the host
   build natively. Keep the function only if all 21 agree on every input.
3. Propose single-token variants (asmlab/data/mutate.py). Keep a variant
   only if it builds everywhere, never faults or hangs, gives the same
   results in all 21 builds, and differs from the original on at least one
   input. A variant that never differs is thrown away, not relabelled as
   equivalent: no test input showing a difference is not proof of equivalence.
4. Disassemble every kept build.

Then the items:

T1. Each DIFFERENT item pairs the original built one way with a variant
    built another way. Each has an EQUIVALENT twin using the same two build
    configurations: either the original built both ways, or the variant
    built both ways. So the classes are exactly balanced, both members of
    every pair always come from different builds, build settings carry no
    information about the label, and variants appear in both classes.
T2. One listing of an original function plus concrete arguments; the answer
    is the value the emulator returned. Inputs are picked to cover as many
    distinct results as the function has.

Output, under ~/asm-lab-data/data/pilot/: t1.jsonl, t2.jsonl, functions.jsonl
(everything, including per-build instructions, so listings can be re-rendered
in another style), meta.json (counts, hashes, what was rejected and why).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from elftools.elf.constants import SH_FLAGS
from elftools.elf.elffile import ELFFile

from asmlab import paths
from asmlab.build.toolchain import COMPILERS, OPT_LEVELS, BuildConfig, BuildError, build, build_native
from asmlab.data import mutate
from asmlab.exec import native
from asmlab.exec.emu import EmuError, Emulator, Image, to_signed32
from asmlab.listing import objdump
from asmlab.listing.format import DEFAULT, count_instructions, format_function

SOURCE = Path(__file__).with_name("pilot_functions.c")
CONFIGS = [BuildConfig(isa, cc, opt) for isa in ("thumb", "arm") for cc in COMPILERS for opt in OPT_LEVELS]
QUICK = BuildConfig("thumb", "gcc", "O1")  # first filter for variants
ISA_LABEL = {"thumb": "thumb/v7e-m", "arm": "arm/v7-a"}  # as in the library corpus

SEED = 0
N_INPUTS = 48
MAX_INSNS = 400_000
VARIANTS_PER_FUNCTION = 4
VARIANT_TRIES = 14
T2_INPUTS_PER_FUNCTION = 8
MASK32 = 0xFFFFFFFF

INT_POOL = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17, 24, 31, 32, 33, 48, 57, 63, 64, 65,
    70, 90, 97, 100, 102, 103, 122, 127, 128, 255, 256, 1000, 4095, 4096, 65535, 65536,
    0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF, 12345, 0xDEADBEEF, 0x55555555, 0xAAAAAAAA,
    0x00FF00FF,
]
BUFFER_LENGTHS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32]


# ---------------------------------------------------------------- source file

@dataclass(frozen=True)
class Spec:
    name: str
    params: tuple[str, ...]  # "u", "i" or "b"
    ret: str  # "u" or "i"
    extra_ints: tuple[int, ...]
    extra_bufs: tuple[bytes, ...]
    source: str  # the C function, named f


_BLOCK = re.compile(r"^//@ (\w+) : ([uib ]+?) -> ([ui])(?:\s+extra: (.*))?$")


def load_specs() -> list[Spec]:
    specs, header, body = [], None, []

    def flush() -> None:
        if header:
            name, params, ret, extra = header
            ints, bufs = [], []
            for tok in re.findall(r'"[^"]*"|\S+', extra or ""):
                if tok.startswith('"'):
                    bufs.append(tok[1:-1].encode())
                else:
                    ints.append(int(tok, 0))
            src = "\n".join(body).strip() + "\n"
            specs.append(Spec(name, tuple(params.split()), ret, tuple(ints), tuple(bufs), src))

    for line in SOURCE.read_text().splitlines():
        m = _BLOCK.match(line)
        if m:
            flush()
            header, body = m.groups(), []
        elif line.startswith("//@"):
            raise ValueError(f"bad block header: {line}")
        elif header:
            body.append(line)
    flush()
    return specs


# --------------------------------------------------------------------- inputs

def _int(rng: random.Random, spec: Spec, signed: bool) -> int:
    r = rng.random()
    if spec.extra_ints and r < 0.35:
        return rng.choice(spec.extra_ints) & MASK32
    if r < 0.70:
        return rng.choice(INT_POOL)
    if r < 0.85:
        return rng.randrange(0, 300)
    if signed and r < 0.93:
        return -rng.randrange(1, 300) & MASK32
    return rng.getrandbits(32)


def _buffer(rng: random.Random, spec: Spec) -> bytes:
    if spec.extra_bufs and rng.random() < 0.3:
        return rng.choice(spec.extra_bufs)
    n = rng.choice(BUFFER_LENGTHS)
    style = rng.choice(["random", "text", "digits", "same", "sorted", "mirror", "hex", "nul", "high", "runs", "twice"])
    letters = b"abcdefghij  "
    if style == "random":
        return bytes(rng.getrandbits(8) for _ in range(n))
    if style == "text":
        return bytes(rng.choice(letters) for _ in range(n))
    if style == "digits":
        return bytes(rng.choice(b"0123456789") for _ in range(n))
    if style == "same":
        return bytes([rng.getrandbits(8)]) * n
    if style == "sorted":
        return bytes(sorted(rng.getrandbits(8) for _ in range(n)))
    if style == "mirror":
        half = bytes(rng.choice(letters) for _ in range(n // 2))
        return half + (b"x" if n % 2 else b"") + half[::-1]
    if style == "hex":
        return bytes(rng.choice(b"0123456789abcdefABCDEF") for _ in range(n))
    if style == "nul":
        data = bytearray(rng.choice(letters) for _ in range(n))
        if n:
            data[rng.randrange(n)] = 0
        return bytes(data)
    if style == "high":
        return bytes(rng.choice([0x7F, 0x80, 0x81, 0xC3, 0xA9, 0x41, 0xFF]) for _ in range(n))
    if style == "runs":
        out = b""
        while len(out) < n:
            out += bytes([rng.choice(letters)]) * rng.randrange(1, 5)
        return out[:n]
    half = bytes(rng.choice(letters) for _ in range(n // 2))
    return half + half


def make_inputs(spec: Spec) -> list[tuple]:
    """Test inputs for one function: a list of argument tuples (int or bytes)."""
    rng = random.Random(f"{SEED}:{spec.name}")
    seen, out = set(), []

    def add(args: tuple) -> None:
        if args not in seen and len(out) < N_INPUTS:
            seen.add(args)
            out.append(args)

    if spec.params == ("u",) or spec.params == ("i",):
        for v in spec.extra_ints + tuple(INT_POOL):
            if len(out) < N_INPUTS - 8:
                add((v & MASK32,))
    if "b" in spec.params:
        for data in (b"", b"a", *spec.extra_bufs):
            add(tuple(data if p == "b" else _int(rng, spec, p == "i") for p in spec.params))
    else:
        for v in (0, 1, 5):
            add(tuple(v for _ in spec.params))
    tries = 0
    while len(out) < N_INPUTS and tries < 10_000:
        tries += 1
        args, last_buf = [], b""
        for p in spec.params:
            if p == "b":
                last_buf = _buffer(rng, spec)
                args.append(last_buf)
            elif last_buf and rng.random() < 0.5:
                args.append(rng.choice(last_buf))  # a byte that occurs in the buffer
            else:
                args.append(_int(rng, spec, p == "i"))
        add(tuple(args))
    return out


def _call_args(args: tuple) -> list:
    """Expand a buffer argument into (data, length) for the calling convention."""
    out = []
    for a in args:
        out += [a, len(a)] if isinstance(a, bytes) else [a]
    return out


# ------------------------------------------------------- building and running

def _has_data(obj: Path) -> bool:
    """True if the object file carries data outside the function's code."""
    with open(obj, "rb") as f:
        for sec in ELFFile(f).iter_sections():
            flags = sec["sh_flags"]
            if (flags & SH_FLAGS.SHF_ALLOC and not flags & SH_FLAGS.SHF_EXECINSTR
                    and sec["sh_size"] > 0 and not sec.name.startswith(".ARM.")):
                return True
    return False


def _run_emulated(elf: Path, cfg: BuildConfig, inputs: list[tuple]) -> list[int]:
    emu = Emulator(Image(elf), cfg.mclass)
    return [emu.call("f", *_call_args(args), max_insns=MAX_INSNS) for args in inputs]


def _check_everywhere(src: Path, inputs: list[tuple], work: Path) -> tuple[list[int], dict] | str:
    """Build `src` in every configuration and run it. Returns (results,
    {config name: instructions}) if all builds and the host agree, otherwise
    a short reason."""
    results, listings = None, {}
    for cfg in CONFIGS:
        try:
            elf = build(src, cfg, work)
        except BuildError:
            return f"does not build for {cfg.name}"
        if _has_data(work / f"{src.stem}.{cfg.name}.o"):
            return f"data outside the function for {cfg.name}"
        try:
            got = _run_emulated(elf, cfg, inputs)
        except EmuError as e:
            return f"faults or hangs for {cfg.name}: {type(e).__name__}"
        if results is None:
            results = got
        elif got != results:
            return f"{cfg.name} disagrees with {CONFIGS[0].name}"
        listings[cfg.name] = objdump.disassemble_function(elf, "f")
    try:
        host = native.run(build_native(src, work), inputs)
    except BuildError:
        return "does not build for the host"
    if host != results:
        return "host run disagrees with emulation"
    return results, listings


def process(spec: Spec) -> dict:
    """Everything for one source function. Runs in a worker process."""
    work = paths.build_dir("pilot") / spec.name
    work.mkdir(parents=True, exist_ok=True)
    header = "#include <stdint.h>\n\n"
    inputs = make_inputs(spec)

    src = work / "orig.c"
    src.write_text(header + spec.source)
    checked = _check_everywhere(src, inputs, work)
    if isinstance(checked, str):
        return {"name": spec.name, "rejected": checked}
    results, listings = checked
    variants = [{"id": "orig", "kind": None, "change": None, "source": spec.source,
                 "differs_on": 0.0, "results": results, "listings": listings}]

    # Candidates, shuffled within each kind, then taken kind by kind in turn.
    rng = random.Random(f"{SEED}:{spec.name}:variants")
    by_kind = {k: [v for v in mutate.variants(spec.source) if v.kind == k] for k in mutate.KINDS}
    for group in by_kind.values():
        rng.shuffle(group)
    order = []
    while any(by_kind.values()):
        for k in mutate.KINDS:
            if by_kind[k]:
                order.append(by_kind[k].pop())

    stats = {"tried": 0, "never_differs": 0, "unusable": 0}
    for cand in order[:VARIANT_TRIES]:
        if len(variants) > VARIANTS_PER_FUNCTION:
            break
        stats["tried"] += 1
        vid = f"m{stats['tried']:02d}"
        vsrc = work / f"{vid}.c"
        vsrc.write_text(header + cand.source)
        try:  # cheap first look: one build
            quick = _run_emulated(build(vsrc, QUICK, work), QUICK, inputs)
        except (BuildError, EmuError):
            stats["unusable"] += 1
            continue
        if quick == results:
            stats["never_differs"] += 1
            continue
        checked = _check_everywhere(vsrc, inputs, work)
        if isinstance(checked, str):
            stats["unusable"] += 1
            continue
        vresults, vlistings = checked
        differs = sum(a != b for a, b in zip(vresults, results)) / len(results)
        variants.append({"id": vid, "kind": cand.kind, "change": cand.change, "source": cand.source,
                         "differs_on": round(differs, 4), "results": vresults, "listings": vlistings})

    return {
        "name": spec.name, "params": list(spec.params), "ret": spec.ret,
        "inputs": [[a.hex() if isinstance(a, bytes) else a for a in args] for args in inputs],
        "variants": variants, "variant_stats": stats,
    }


# ---------------------------------------------------------------------- items

def _text(variant: dict, cfg: BuildConfig) -> str:
    insns = [tuple(i) for i in variant["listings"][cfg.name]]
    return format_function("func", ISA_LABEL[cfg.isa], insns, DEFAULT)


def _side(variant: dict, cfg: BuildConfig) -> dict:
    insns = [tuple(i) for i in variant["listings"][cfg.name]]
    return {"variant": variant["id"], "config": cfg.name, "asm": _text(variant, cfg),
            "instructions": count_instructions(insns)}


def _length_tier(n: int) -> str:
    """By instructions shown, both listings together. Roughly thirds of the pilot."""
    return "short" if n < 30 else "medium" if n < 55 else "long"


def t1_items(rec: dict) -> list[dict]:
    rng = random.Random(f"{SEED}:{rec['name']}:t1")
    orig, items, used = rec["variants"][0], [], set()
    for n, var in enumerate(rec["variants"][1:]):
        for isa in ("thumb", "arm"):
            cfgs = [c for c in CONFIGS if c.isa == isa]
            # The EQUIVALENT twin alternates between original/original and
            # variant/variant, so variants are seen in both classes.
            base = orig if (n + (isa == "arm")) % 2 == 0 else var
            pairs = [(x, y) for x in cfgs for y in cfgs
                     if x != y and (x.name, y.name) not in used
                     and _text(base, x) != _text(base, y) and _text(orig, x) != _text(var, y)]
            if not pairs:
                continue
            x, y = rng.choice(pairs)
            used.add((x.name, y.name))
            swap = rng.random() < 0.5
            for label, sides in (("DIFFERENT", (_side(orig, x), _side(var, y))),
                                 ("EQUIVALENT", (_side(base, x), _side(base, y)))):
                a, b = sides[::-1] if swap else sides
                total = a["instructions"] + b["instructions"]
                items.append({
                    "id": f"t1-{rec['name']}-{var['id']}-{isa}-{label[:4].lower()}",
                    "task": "t1", "function": rec["name"], "label": label, "a": a, "b": b,
                    # Fields to slice results by. An EQUIVALENT item carries the
                    # kind of its DIFFERENT twin, so each slice stays balanced.
                    "kind": var["kind"], "isa": isa,
                    "compilers": "same compiler" if x.compiler == y.compiler else "GCC against Clang",
                    "o0": "one side O0" if "O0" in (x.opt, y.opt) else "both optimised",
                    "length": _length_tier(total), "differs_on": var["differs_on"],
                })
    return items


def _decode(args: list) -> tuple:
    return tuple(bytes.fromhex(a) if isinstance(a, str) else a for a in args)


def t2_items(rec: dict) -> list[dict]:
    rng = random.Random(f"{SEED}:{rec['name']}:t2")
    orig = rec["variants"][0]
    # Group inputs by result, then deal them out one result at a time, so a
    # function with rare results still gets them asked about.
    groups: dict[int, list[int]] = {}
    for i, r in enumerate(orig["results"]):
        groups.setdefault(r, []).append(i)
    pools = list(groups.values())
    rng.shuffle(pools)
    for pool in pools:
        rng.shuffle(pool)
    chosen = []
    while len(chosen) < T2_INPUTS_PER_FUNCTION and any(pools):
        for pool in pools:
            if pool and len(chosen) < T2_INPUTS_PER_FUNCTION:
                chosen.append(pool.pop())
    cfgs = [rng.choice([c for c in CONFIGS if c.isa == isa]) for isa in ("thumb", "arm")]
    items = []
    for k, i in enumerate(chosen):
        cfg = cfgs[k % 2]
        side = _side(orig, cfg)
        value = orig["results"][i]
        answer = to_signed32(value) if rec["ret"] == "i" else value
        args = []
        for p, a in zip(rec["params"], rec["inputs"][i]):
            args.append({"kind": p, "value": to_signed32(a) if p == "i" else a})
        items.append({
            "id": f"t2-{rec['name']}-{cfg.isa}-{k}", "task": "t2", "function": rec["name"],
            "config": cfg.name, "asm": side["asm"], "instructions": side["instructions"],
            "args": args, "signed": rec["ret"] == "i", "answer": answer,
            "isa": cfg.isa, "o0": "O0" if cfg.opt == "O0" else "optimised",
            "length": _length_tier(2 * side["instructions"]),
            "has_buffer": "buffer argument" if "b" in rec["params"] else "integers only",
        })
    return items


# ----------------------------------------------------------------------- main

def _write(path: Path, rows: list[dict]) -> str:
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _version(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()[0]


def build_dataset(out_dir: Path | None = None, workers: int | None = None, items_only: bool = False) -> dict:
    """Build everything, or with items_only remake the items from the stored
    functions.jsonl without compiling or running anything."""
    out_dir = out_dir or paths.data_dir("pilot")
    specs = load_specs()
    if items_only:
        records = [json.loads(line) for line in (out_dir / "functions.jsonl").read_text().splitlines()]
        records += json.loads((out_dir / "meta.json").read_text()).get("rejected_records", [])
    else:
        workers = workers or max(1, (os.cpu_count() or 2) - 2)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(process, specs))

    kept = [r for r in records if "rejected" not in r]
    t1 = [item for r in kept for item in t1_items(r)]
    t2 = [item for r in kept for item in t2_items(r)]
    meta = {
        "seed": SEED, "style": "default", "configs": [c.name for c in CONFIGS],
        "functions": {"written": len(specs), "kept": len(kept),
                      "rejected": {r["name"]: r["rejected"] for r in records if "rejected" in r}},
        "variants": {
            "kept": sum(len(r["variants"]) - 1 for r in kept),
            "tried": sum(r["variant_stats"]["tried"] for r in kept),
            "never_differs": sum(r["variant_stats"]["never_differs"] for r in kept),
            "unusable": sum(r["variant_stats"]["unusable"] for r in kept),
        },
        "items": {"t1": len(t1), "t2": len(t2)},
        "sha256": {"t1": _write(out_dir / "t1.jsonl", t1), "t2": _write(out_dir / "t2.jsonl", t2)},
        "toolchain": {"gcc": _version(["arm-none-eabi-gcc", "--version"]),
                      "clang": _version(["clang", "--version"]),
                      "host": _version(["gcc", "--version"])},
        "rejected_records": [r for r in records if "rejected" in r],
    }
    _write(out_dir / "functions.jsonl", kept)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():  # keep the record of an earlier --decompile
        old = json.loads(meta_path.read_text())
        if "decomp" in old:
            meta["decomp"] = old["decomp"]
            meta["sha256"]["decomp"] = old["sha256"]["decomp"]
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def decompile_builds(out_dir: Path | None = None, batches: int = 6) -> dict:
    """Decompile, with Ghidra, every build that an item shows.

    Writes decomp.jsonl beside the items: one row per (function, variant,
    build configuration). The items themselves are not touched, so their
    frozen hashes stay valid; the harness joins the two when a run asks for
    decompiler text.
    """
    from asmlab.listing import ghidra

    out_dir = out_dir or paths.data_dir("pilot")
    keys = set()
    for line in (out_dir / "t1.jsonl").read_text().splitlines():
        item = json.loads(line)
        keys |= {(item["function"], item[s]["variant"], item[s]["config"]) for s in ("a", "b")}
    for line in (out_dir / "t2.jsonl").read_text().splitlines():
        item = json.loads(line)
        keys.add((item["function"], "orig", item["config"]))

    files = {}
    for function, variant, config in sorted(keys):
        elf = paths.build_dir("pilot") / function / f"{variant}.{config}.elf"
        if not elf.exists():
            raise FileNotFoundError(f"{elf} is missing; rebuild with ./lab python -m asmlab.data.pilot")
        files[f"{function}__{variant}__{config}"] = elf
    results = ghidra.decompile(files, batches=batches)

    rows = []
    for function, variant, config in sorted(keys):
        d = results[f"{function}__{variant}__{config}"]
        rows.append({"function": function, "variant": variant, "config": config,
                     "decomp": d.text, "return_forced": d.return_forced})
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["decomp"] = {
        "ghidra": ghidra.version(), "builds": len(rows),
        "failed": sum(1 for r in rows if not r["decomp"]),
        "return_forced": sum(1 for r in rows if r["return_forced"]),
    }
    meta["sha256"]["decomp"] = _write(out_dir / "decomp.jsonl", rows)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return {"decomp": meta["decomp"], "sha256": meta["sha256"]["decomp"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0, help="print this many items of each task and exit")
    ap.add_argument("--items", action="store_true",
                    help="remake the items from the stored builds, without compiling")
    ap.add_argument("--decompile", action="store_true",
                    help="decompile the builds the items use, with Ghidra (about ten minutes)")
    ap.add_argument("--format", default="asm", choices=("asm", "decomp", "both"),
                    help="with --show: which input format to print")
    args = ap.parse_args()
    if args.show:
        from asmlab.evalkit import datasets, prompts

        for task in ("t1", "t2"):
            items, _ = datasets.load("pilot", task, with_decomp=args.format != "asm")
            for item in random.Random(0).sample(items, args.show):
                print(f"===== {item['id']}   answer: {item.get('label', item.get('answer'))}")
                print(prompts.render(task, item, args.format))
        return
    if args.decompile:
        print(json.dumps(decompile_builds(), indent=2))
        return
    meta = build_dataset(items_only=args.items)
    meta.pop("rejected_records")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
