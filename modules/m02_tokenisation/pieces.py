"""Show how each tokenizer cuts up a piece of text. Supplied.

    ./lab python -m modules.m02_tokenisation.pieces "ldr.w r3, [r4, #396]"
    ./lab python -m modules.m02_tokenisation.pieces "add.w r1, r5, #2147483648" "add.w r1, r5, #0x80000000"

Run measure.py first: it downloads the tokenizers and trains the BPE merges.
"""

from __future__ import annotations

import json
import sys

from asmlab import paths
from modules.m02_tokenisation import bpe
from modules.m02_tokenisation.measure import BPE_VOCABS, HF_TOKENIZERS


def main() -> None:
    texts = sys.argv[1:] or ["ldr.w r3, [r4, #396]"]
    splitters = {}
    for size in BPE_VOCABS:
        path = paths.runs_dir("m02") / f"merges_{size}.json"
        if path.exists():
            merges = [tuple(p) for p in json.loads(path.read_text())]
            table = bpe.vocab(merges)
            splitters[f"your BPE, {size}"] = lambda t, m=merges, v=table: [
                v[i].decode(errors="replace") for i in bpe.encode(t, m)
            ]
    from tokenizers import Tokenizer

    for name, repo in HF_TOKENIZERS.items():
        try:
            tok = Tokenizer.from_pretrained(repo)
        except Exception:
            continue
        splitters[name] = lambda t, tok=tok: [
            tok.decode([i]) for i in tok.encode(t, add_special_tokens=False).ids
        ]

    for text in texts:
        print(f"\n{text!r}")
        for name, split in splitters.items():
            parts = split(text)
            print(f"  {name:<16}{len(parts):>3}  " + "|".join(parts))


if __name__ == "__main__":
    main()
