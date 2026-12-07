"""Corpus loading and a character-level tokenizer. Supplied.

Module 2 replaces character-level tokens with something better. For now one
character is one token, which keeps the vocabulary tiny (58 symbols) and lets
you read the model's output directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from asmlab import paths
from asmlab.data import libcorpus


class CharTokenizer:
    def __init__(self, chars: str) -> None:
        self.chars = "".join(sorted(set(chars)))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> torch.Tensor:
        """Text to a 1-D tensor of token ids (int64)."""
        return torch.tensor([self.stoi[c] for c in text], dtype=torch.long)

    def decode(self, ids) -> str:
        return "".join(self.chars[int(i)] for i in ids)


def load_corpus() -> tuple[CharTokenizer, torch.Tensor, torch.Tensor]:
    """Returns (tokenizer, train ids, val ids). Builds the corpus on first use.

    The id tensors are 1-D, on the CPU: the whole corpus as one long sequence.
    """
    d: Path = paths.data_dir("libcorpus")
    if not (d / "meta.json").exists():
        print("building the assembly corpus (one time)...")
        libcorpus.build(d)
    train_text = (d / "train.txt").read_text()
    val_text = (d / "val.txt").read_text()
    tok = CharTokenizer(train_text + val_text)
    cache = d / "char_ids.pt"
    if cache.exists():
        saved = torch.load(cache)
        if saved["chars"] == tok.chars:
            return tok, saved["train"], saved["val"]
    train, val = tok.encode(train_text), tok.encode(val_text)
    torch.save({"chars": tok.chars, "train": train, "val": val}, cache)
    return tok, train, val


def corpus_meta() -> dict:
    return json.loads((paths.data_dir("libcorpus") / "meta.json").read_text())
