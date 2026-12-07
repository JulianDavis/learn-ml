"""Where bulky files go. Everything here is outside the repository."""

import os
from pathlib import Path


def data_root() -> Path:
    """Root for build output, datasets and runs (ASMLAB_DATA)."""
    root = Path(os.environ.get("ASMLAB_DATA", Path.home() / "asm-lab-data"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def data_dir(name: str) -> Path:
    """A named directory for corpora and datasets."""
    path = data_root() / "data" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def runs_dir(name: str) -> Path:
    """A named directory for checkpoints, logs and run results."""
    path = data_root() / "runs" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_dir(name: str) -> Path:
    """A named directory for compiler output."""
    path = data_root() / "build" / name
    path.mkdir(parents=True, exist_ok=True)
    return path
