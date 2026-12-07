"""Fast BPE with NumPy. Supplied.

Does exactly what your bpe.py does, including the tie-breaking rule, but
vectorised, so the experiments can use megabytes of text. The tests check
that your version and this one agree. Read it after you finish yours: it is
a small lesson in turning Python loops into array operations.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _apply(ids: np.ndarray, a: int, b: int, new_id: int) -> np.ndarray:
    hit = np.flatnonzero((ids[:-1] == a) & (ids[1:] == b))
    if hit.size == 0:
        return ids
    if a == b:
        # Runs like "aaa" match at overlapping positions; keep left to right.
        keep, last = [], -2
        for i in hit.tolist():
            if i > last + 1:
                keep.append(i)
                last = i
        hit = np.asarray(keep)
    ids[hit] = new_id
    return np.delete(ids, hit + 1)


def fast_train(data: bytes, vocab_size: int) -> list[tuple[int, int]]:
    ids = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    merges: list[tuple[int, int]] = []
    for new_id in range(256, vocab_size):
        if len(ids) < 2:
            break
        keys = ids[:-1] * 65536 + ids[1:]
        uniq, first, counts = np.unique(keys, return_index=True, return_counts=True)
        tied = np.flatnonzero(counts == counts.max())
        best = tied[np.argmin(first[tied])]  # most frequent; earliest wins a tie
        a, b = divmod(int(uniq[best]), 65536)
        merges.append((a, b))
        ids = _apply(ids, a, b, new_id)
    return merges


def fast_encode(data: bytes, merges: list[tuple[int, int]]) -> np.ndarray:
    ids = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    for n, (a, b) in enumerate(merges):
        ids = _apply(ids, a, b, 256 + n)
    return ids


def cached_merges(path: Path, data: bytes, vocab_size: int) -> list[tuple[int, int]]:
    """Train once and keep the result on disk."""
    if path.exists():
        return [tuple(p) for p in json.loads(path.read_text())]
    merges = fast_train(data, vocab_size)
    path.write_text(json.dumps(merges))
    return merges
