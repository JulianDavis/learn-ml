"""Decompile functions with Ghidra, in batches, from inside WSL.

Ghidra is installed on the Windows side (configs/tools.yaml). WSL can start
Windows programs, so this module copies the ELF files to a Windows scratch
directory, runs Ghidra's headless analyser on the whole directory in one
process, and reads back one .c file per ELF.

    decompile({"some-name": Path("a.elf"), ...}) -> {"some-name": Decompiled(text, return_forced), ...}

One Ghidra process per batch, not per file: starting the JVM costs far more
than analysing a small function. Several batches run side by side.

The text is Ghidra's own output for the function, with trailing whitespace
removed. What is set up in Ghidra before decompiling, and why, is described
at the top of ghidra_scripts/AsmlabDecompile.java.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).with_name("ghidra_scripts")


class GhidraError(RuntimeError):
    pass


@dataclass(frozen=True)
class Decompiled:
    text: str  # "" if Ghidra failed
    return_forced: bool  # Ghidra saw no return value; a 32-bit one was declared (see the script)


def _config() -> dict:
    cfg = yaml.safe_load((REPO / "configs" / "tools.yaml").read_text())["ghidra"]
    if os.environ.get("ASMLAB_GHIDRA"):
        cfg["install_dir"] = os.environ["ASMLAB_GHIDRA"]
    return cfg


def _to_wsl(windows_path: str) -> Path:
    return Path(subprocess.run(["wslpath", "-u", windows_path], capture_output=True, text=True, check=True).stdout.strip())


def _to_windows(path: Path) -> str:
    return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()


def _run_batch(index: int, files: dict[str, Path], cfg: dict, timeout: int) -> None:
    work = _to_wsl(cfg["work_dir"]) / f"batch{index:02d}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "in").mkdir(parents=True)
    (work / "out").mkdir()
    (work / "project").mkdir()
    for name, elf in files.items():
        shutil.copyfile(elf, work / "in" / name)

    cmd = [
        "cmd.exe", "/c", cfg["install_dir"] + r"\support\analyzeHeadless.bat",
        _to_windows(work / "project"), "asmlab", "-import", _to_windows(work / "in"),
        "-scriptPath", _to_windows(SCRIPTS), "-postScript", "AsmlabDecompile.java", _to_windows(work / "out"),
        "-deleteProject", "-analysisTimeoutPerFile", "120",
    ]
    # Windows programs cannot start in a WSL directory; start in the work directory.
    proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, errors="replace", timeout=timeout)
    (work / "ghidra.log").write_text(proc.stdout + "\n" + proc.stderr)
    if not any((work / "out").glob("*.c")):
        raise GhidraError(f"Ghidra produced nothing for batch {index}; see {work / 'ghidra.log'}")


def version() -> str:
    """Version of the configured Ghidra install, e.g. "12.0.4"."""
    props = _to_wsl(_config()["install_dir"]) / "Ghidra" / "application.properties"
    for line in props.read_text().splitlines():
        if line.startswith("application.version="):
            return line.split("=", 1)[1].strip()
    return "unknown"


def normalise(text: str) -> str:
    """Whitespace only: no trailing spaces, no blank lines at either end."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n" if lines else ""


def _key(elf: Path) -> str:
    """Cache key: the ELF's bytes and the script that decompiles it."""
    script = (SCRIPTS / "AsmlabDecompile.java").read_bytes()
    return hashlib.sha1(script + Path(elf).read_bytes()).hexdigest()


def _harvest(work_root: Path, cache: Path) -> None:
    """Move finished outputs of earlier batches, including interrupted ones,
    into the cache, so a rerun only does what is missing."""
    for batch in sorted(work_root.glob("batch*")):
        for produced in (batch / "out").glob("*.c"):
            source = batch / "in" / produced.stem
            if source.exists() and produced.stat().st_size > 0:
                key = _key(source)
                shutil.copyfile(produced, cache / f"{key}.c")
                if produced.with_suffix(".forced").exists():
                    (cache / f"{key}.forced").touch()
        shutil.rmtree(batch, ignore_errors=True)


def decompile(files: dict[str, Path], batches: int = 4, timeout: int = 7200) -> dict[str, Decompiled]:
    """Decompile function f of each ELF. Keys are names you choose (they
    become file names, so no path separators). Empty text means Ghidra
    failed on that file.

    Results are cached on the Windows side by file content, so calling this
    again, or after an interruption, only decompiles what is new.
    """
    cfg = _config()
    work_root = _to_wsl(cfg["work_dir"])
    cache = work_root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    _harvest(work_root, cache)

    keys = {name: _key(elf) for name, elf in files.items()}
    todo = sorted(name for name, key in keys.items() if not (cache / f"{key}.c").exists())
    if todo:
        batches = max(1, min(batches, len(todo)))
        chunks = [{n: files[n] for n in todo[i::batches]} for i in range(batches)]
        with ThreadPoolExecutor(max_workers=batches) as pool:
            list(pool.map(lambda job: _run_batch(job[0], job[1], cfg, timeout), enumerate(chunks)))
        _harvest(work_root, cache)

    out = {}
    for name, key in keys.items():
        produced = cache / f"{key}.c"
        text = normalise(produced.read_text()) if produced.exists() else ""
        out[name] = Decompiled(text, (cache / f"{key}.forced").exists())
    return out
