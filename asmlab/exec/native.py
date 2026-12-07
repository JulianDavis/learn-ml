"""Run a function from a host shared library, in a separate process.

Used to cross-check the emulator: the same C source compiled for the host
must give the same results as the ARM build under emulation. A function for
which the two disagree depends on undefined or implementation-defined
behaviour and is discarded.

The call happens in a child process because a variant under test may crash
or never return.

    run(lib, inputs) -> list of unsigned 32-bit results, or None if the child
                        crashed or timed out

Each input is a tuple of arguments: an int, or bytes for a buffer, which is
passed as (pointer, length).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run(lib: Path, inputs: list[tuple], name: str = "f", timeout: float = 20.0) -> list[int] | None:
    payload = json.dumps({
        "lib": str(lib),
        "name": name,
        "inputs": [[a.hex() if isinstance(a, bytes) else a for a in args] for args in inputs],
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "asmlab.exec.native"],
            input=payload, capture_output=True, text=True, timeout=timeout, cwd=REPO,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return None
    return json.loads(proc.stdout)


def _child() -> None:
    import ctypes

    job = json.loads(sys.stdin.read())
    fn = getattr(ctypes.CDLL(job["lib"]), job["name"])
    fn.restype = ctypes.c_uint32
    results = []
    for args in job["inputs"]:
        call = []
        for a in args:
            if isinstance(a, str):  # hex-encoded buffer
                data = bytes.fromhex(a)
                call.append((ctypes.c_uint8 * len(data)).from_buffer_copy(data))
                call.append(ctypes.c_uint32(len(data)))
            else:
                call.append(ctypes.c_uint32(a & 0xFFFFFFFF))
        results.append(fn(*call))
    sys.stdout.write(json.dumps(results))


if __name__ == "__main__":
    _child()
