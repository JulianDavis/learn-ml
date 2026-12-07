"""Load a frozen dataset and check that it is the one the project agreed on.

configs/datasets.yaml records the SHA-256 of every frozen file. A file whose
hash differs is refused: scores on different data cannot be compared, and a
test set that changes quietly is the commonest way to fool yourself. Changing
a frozen set on purpose means updating the hash there and writing down why in
PLAN.md section 13.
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


def load(name: str, task: str) -> tuple[list[dict], str]:
    """Returns (items, sha256 of the file)."""
    entry = yaml.safe_load(REGISTRY.read_text())[name]
    path = paths.data_dir(entry["dir"]) / f"{task}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Build it with: {entry['build']}")
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    expected = entry["sha256"][task]
    if sha != expected:
        raise DatasetChanged(
            f"{path} has hash {sha[:12]}, but configs/datasets.yaml froze {expected[:12]}.\n"
            "Scores on it would not be comparable with earlier ones. If the change is\n"
            "intended, update the hash in configs/datasets.yaml and record the decision\n"
            "in PLAN.md section 13."
        )
    return [json.loads(line) for line in data.decode().splitlines()], sha
