"""Print the tokens a BPE vocabulary learned from the assembly corpus. Supplied.

    ./lab python -m modules.m02_tokenisation.show_vocab            # vocab 512
    ./lab python -m modules.m02_tokenisation.show_vocab --vocab 2048 --last 60

Uses your bpe.vocab(). Run measure.py first (it trains and caches the merges).
"""

from __future__ import annotations

import argparse
import json

from asmlab import paths
from modules.m02_tokenisation import bpe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--first", type=int, default=40, help="show the first N learned tokens")
    ap.add_argument("--last", type=int, default=40, help="show the last N learned tokens")
    args = ap.parse_args()

    path = paths.runs_dir("m02") / f"merges_{args.vocab}.json"
    if not path.exists():
        raise SystemExit("run ./lab python -m modules.m02_tokenisation.measure first")
    merges = [tuple(p) for p in json.loads(path.read_text())]
    table = bpe.vocab(merges)

    def show(ids):
        for i in ids:
            print(f"{i:5d}  {table[i].decode(errors='replace')!r}")

    print(f"first {args.first} learned tokens (most frequent pairs):")
    show(range(256, min(256 + args.first, len(table))))
    print(f"\nlast {args.last} learned tokens:")
    show(range(max(256, len(table) - args.last), len(table)))


if __name__ == "__main__":
    main()
