"""Train your Module 1 model on BPE tokens instead of characters. Supplied.

    ./lab python -m modules.m02_tokenisation.bpe_lm
    ./lab python -m modules.m02_tokenisation.bpe_lm --vocab 2048

Needs a finished Module 1 (your model.py and train.py) and its small-preset
run, to compare against.

The point: losses from models with different tokenizers cannot be compared
directly. A loss "per token" depends on how much text a token covers. To
compare, convert to loss per character:

    loss per character = loss per token * (tokens / characters)

Same model size, same number of steps, same context length in tokens. The
BPE model sees several times more text in each window.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

from asmlab import paths
from modules.m01_tiny_transformer.model import GPT, Config
from modules.m01_tiny_transformer.train import PRESETS, fit
from modules.m02_tokenisation import bpe
from modules.m02_tokenisation.fast import cached_merges, fast_encode

BPE_TRAIN_BYTES = 500_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = paths.data_dir("libcorpus")
    train_text, val_text = (d / "train.txt").read_text(), (d / "val.txt").read_text()
    merges = cached_merges(
        paths.runs_dir("m02") / f"merges_{args.vocab}.json",
        train_text.encode()[:BPE_TRAIN_BYTES], args.vocab,
    )
    train_ids = torch.from_numpy(fast_encode(train_text.encode(), merges))
    val_ids = torch.from_numpy(fast_encode(val_text.encode(), merges))
    tokens_per_char = len(val_ids) / len(val_text)
    print(f"vocab={args.vocab}  train tokens={len(train_ids):,}  val tokens={len(val_ids):,}")
    print(f"{1 / tokens_per_char:.2f} characters per token on the validation text")
    print(f"loss of a uniform guess: ln({args.vocab}) = {math.log(args.vocab):.3f} per token")

    model_kwargs, tc = PRESETS["small"]
    cfg = Config(vocab_size=args.vocab, **model_kwargs)
    model = GPT(cfg).to(device)
    print(f"params={model.n_params():,}  context={cfg.block_size} tokens "
          f"(about {cfg.block_size / tokens_per_char:.0f} characters)")

    start = time.time()
    history = fit(model, train_ids, val_ids, tc, device)
    seconds = time.time() - start

    best = min(h["val"] for h in history)
    per_char = best * tokens_per_char
    result = {
        "vocab": args.vocab, "seconds": round(seconds, 1), "history": history,
        "tokens_per_char": tokens_per_char,
        "best_val_per_token": best, "best_val_per_char": per_char,
    }
    out = paths.runs_dir(f"m02/bpe_lm_{args.vocab}")
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")

    print(f"\nbest val loss: {best:.3f} per token = {per_char:.3f} per character")
    baseline = paths.runs_dir("m01/small") / "result.json"
    if baseline.exists():
        base = min(h["val"] for h in json.loads(baseline.read_text())["history"])
        print(f"character-level small model (Module 1): {base:.3f} per character")
    else:
        print("(no Module 1 small run found to compare against)")

    prompt = "memcpy: @ thumb/v7e-m\n"
    ids = torch.tensor([bpe.encode(prompt, merges)], device=device)
    model.eval()
    print("--- sample ---")
    print(bpe.decode(model.generate(ids, 150, temperature=0.8, top_k=20)[0].tolist(), merges))


if __name__ == "__main__":
    main()
