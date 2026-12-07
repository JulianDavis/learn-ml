"""Module 1: the training loop.

The functions marked TODO are yours (steps 7 and 8). The command line at the
bottom is supplied and calls them:

    ./lab python -m modules.m01_tiny_transformer.train --preset small
    ./lab python -m modules.m01_tiny_transformer.train --preset medium

You may use torch.optim.AdamW and torch.nn.utils.clip_grad_norm_.
"""

from __future__ import annotations

import argparse
import json
import math  # noqa: F401  (you will want math.cos)
import time
from dataclasses import asdict, dataclass

import torch

from asmlab import paths
from modules.m01_tiny_transformer.data import load_corpus
from modules.m01_tiny_transformer.model import GPT, Config


@dataclass
class TrainConfig:
    max_steps: int = 2000
    batch_size: int = 64
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 50


# --------------------------------------------------------------------------
# Step 7. Batches, the learning-rate schedule, one training step.
# --------------------------------------------------------------------------

def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw a random batch of training examples from a long token sequence.

    data: 1-D int64 tensor on the CPU, the whole corpus.
    Returns (x, y), both (batch_size, block_size), int64, on `device`.

    Each row of x is block_size consecutive tokens starting at a random
    offset. The matching row of y is the same window shifted one token to
    the right: y[b, t] is the token that follows x[b, t]. The model is
    trained to predict y from x, at every position at once.
    """
    raise NotImplementedError  # TODO step 7


def lr_at(step: int, tc: TrainConfig) -> float:
    """Learning rate for a step: linear warmup, then cosine decay.

    step < warmup_steps:   max_lr * (step + 1) / warmup_steps
    step >= max_steps:     min_lr
    otherwise:             min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * p))
                           where p = (step - warmup_steps) / (max_steps - warmup_steps)
    """
    raise NotImplementedError  # TODO step 7


def train_step(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    grad_clip: float,
) -> float:
    """One update. Returns the loss before the update, as a Python float.

    The same loop you wrote in Module 0: clear old gradients, forward, loss,
    backward, then let the optimizer update the weights. One addition: before
    the optimizer step, clip the gradient norm to grad_clip
    (torch.nn.utils.clip_grad_norm_).
    """
    raise NotImplementedError  # TODO step 7


# --------------------------------------------------------------------------
# Step 8. Evaluation and the full loop.
# --------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(
    model: GPT, data: torch.Tensor, batch_size: int, n_batches: int, device: torch.device
) -> float:
    """Average loss over n_batches random batches from `data`.

    Batches come from get_batch with model.cfg.block_size. Put the model in eval mode while measuring and restore the mode it was
    in afterwards. Returns a Python float.
    """
    raise NotImplementedError  # TODO step 8


def fit(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    tc: TrainConfig,
    device: torch.device,
    log=print,
) -> list[dict]:
    """Train the model. Returns the evaluation history.

    Create one torch.optim.AdamW over model.parameters() with
    weight_decay=tc.weight_decay. Then for step in 0 .. tc.max_steps - 1:

      - set the optimizer's learning rate to lr_at(step, tc)
        (for group in optimizer.param_groups: group["lr"] = ...)
      - draw a batch from train_data and run train_step
      - if step % tc.eval_every == 0, or it is the last step: estimate the
        loss on train_data and on val_data (tc.eval_batches batches each),
        append {"step": step, "train": ..., "val": ..., "lr": ...} to the
        history, and call log() with a one-line summary.

    The block size comes from model.cfg.block_size.
    """
    raise NotImplementedError  # TODO step 8


# --------------------------------------------------------------------------
# Command line. Supplied.
# --------------------------------------------------------------------------

PRESETS = {
    # name: (model settings, training settings)
    "small": (
        dict(block_size=128, n_layer=4, n_head=4, d_model=128),
        TrainConfig(max_steps=2000, batch_size=64, max_lr=1e-3, eval_every=250),
    ),
    "medium": (
        dict(block_size=256, n_layer=6, n_head=6, d_model=384),
        TrainConfig(max_steps=5000, batch_size=64, max_lr=1e-3, eval_every=500),
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="small")
    ap.add_argument("--steps", type=int, help="override the preset's max_steps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok, train_data, val_data = load_corpus()
    model_kwargs, tc = PRESETS[args.preset]
    if args.steps:
        tc.max_steps = args.steps
    cfg = Config(vocab_size=tok.vocab_size, **model_kwargs)
    model = GPT(cfg).to(device)
    print(f"preset={args.preset} params={model.n_params():,} device={device}")
    print(f"corpus: train={len(train_data):,} val={len(val_data):,} tokens, vocab={tok.vocab_size}")
    print(f"loss of a uniform guess: ln({tok.vocab_size}) = {math.log(tok.vocab_size):.3f}")

    start = time.time()
    history = fit(model, train_data, val_data, tc, device)
    seconds = time.time() - start

    out = paths.runs_dir(f"m01/{args.preset}")
    torch.save({"cfg": asdict(cfg), "chars": tok.chars, "state": model.state_dict()}, out / "model.pt")
    result = {
        "preset": args.preset, "params": model.n_params(), "seconds": round(seconds, 1),
        "final_train": history[-1]["train"], "final_val": history[-1]["val"],
        "history": history, "train_config": asdict(tc), "model_config": asdict(cfg),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"done in {seconds:.0f}s: train {result['final_train']:.3f}, val {result['final_val']:.3f}")
    print(f"saved to {out}")

    prompt = "memcpy: @ thumb/v7e-m\n"
    ids = tok.encode(prompt).unsqueeze(0).to(device)
    model.eval()
    print("--- sample ---")
    print(tok.decode(model.generate(ids, 400, temperature=0.8, top_k=20)[0].tolist()))


if __name__ == "__main__":
    main()
