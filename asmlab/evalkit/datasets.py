"""Load a frozen dataset and check that it is the one the project agreed on.

configs/datasets.yaml records the SHA-256 of every frozen file. A file whose
hash differs is refused: scores on different data cannot be compared, and a
test set that changes quietly is the commonest way to fool yourself. Changing
a frozen set on purpose means updating the hash there and writing down why in
PLAN.md section 13.

Decompiler text lives in its own frozen file, decomp.jsonl, keyed by
(function, variant, build configuration). It is joined onto the items when a
run asks for it, so adding it did not change the items or their hashes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from asmlab import paths

REPO = Path(__file__).resolve().parents[2]
REGISTRY = REPO / "configs" / "datasets.yaml"


class DatasetChanged(RuntimeError):
    pass


def registry(name: str) -> dict:
    return yaml.safe_load(REGISTRY.read_text())[name]


def _read(name: str, part: str, how_to_build: str) -> tuple[list[dict], str]:
    entry = registry(name)
    path = paths.data_dir(entry["dir"]) / f"{part}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Build it with: {how_to_build}")
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    expected = entry["sha256"][part]
    if sha != expected:
        raise DatasetChanged(
            f"{path} has hash {sha[:12]}, but configs/datasets.yaml froze {expected[:12]}.\n"
            "Scores on it would not be comparable with earlier ones. If the change is\n"
            "intended, update the hash in configs/datasets.yaml and record the decision\n"
            "in PLAN.md section 13."
        )
    return [json.loads(line) for line in data.decode().splitlines()], sha


def load(name: str, task: str, with_decomp: bool = False) -> tuple[list[dict], str]:
    """Returns (items, sha256 of the items file).

    With with_decomp, every function shown by an item also carries the Ghidra
    decompiler's text, under the key "decomp" next to "asm".
    """
    entry = registry(name)
    items, sha = _read(name, task, entry["build"])
    if with_decomp:
        rows, _ = _read(name, "decomp", entry["build_decomp"])
        table = {(r["function"], r["variant"], r["config"]): r["decomp"] for r in rows}
        for item in items:
            if task == "t1":
                for side in ("a", "b"):
                    key = (item["function"], item[side]["variant"], item[side]["config"])
                    item[side]["decomp"] = table[key]
            else:
                item["decomp"] = table[(item["function"], "orig", item["config"])]
    return items, sha
