"""Model loading and shared helpers for Module 3. Supplied.

    ./lab python -m modules.m03_inference.common

downloads the model on first use (988 MB, into ~/.cache/huggingface) and
prints what it is.

The model: Qwen2.5-Coder-0.5B-Instruct. 494M parameters, Apache 2.0 licence,
a small member of a family of code models. Small enough to load in seconds
and inspect by hand; the same architecture as the multi-billion-parameter
models, and the same architecture you wrote in Module 1.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from asmlab import paths

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID)


def load_model(dtype: torch.dtype = torch.float32, device: torch.device = DEVICE):
    """The model in eval mode, on `device`, with weights stored as `dtype`."""
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    return model.to(device).eval()


def assembly_sample(n_chars: int = 20_000) -> str:
    """The start of the library corpus validation text (see Module 1)."""
    d = paths.data_dir("libcorpus")
    if not (d / "val.txt").exists():
        from asmlab.data import libcorpus

        libcorpus.build(d)
    return (d / "val.txt").read_text()[:n_chars]


@torch.no_grad()
def loss_on_text(model, tok, text: str, window: int = 512) -> tuple[float, float]:
    """Average next-token loss of `model` on `text`.

    Returns (loss per token, loss per character), in nats. The text is cut
    into windows of `window` tokens; the first token of each window has no
    context and is not scored.
    """
    ids = tok(text, return_tensors="pt").input_ids[0].to(model.device)
    total, count = 0.0, 0
    for start in range(0, len(ids) - 1, window):
        chunk = ids[start : start + window + 1]
        if len(chunk) < 2:
            break
        logits = model(chunk[None, :-1]).logits[0].float()
        total += torch.nn.functional.cross_entropy(logits, chunk[1:], reduction="sum").item()
        count += len(chunk) - 1
    return total / count, total / len(text)


def main() -> None:
    tok = load_tokenizer()
    model = load_model()
    cfg = model.config
    n = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_ID}")
    print(f"  parameters      {n:,}")
    print(f"  layers          {cfg.num_hidden_layers}")
    print(f"  width (d_model) {cfg.hidden_size}")
    print(f"  attention heads {cfg.num_attention_heads}")
    print(f"  vocabulary      {cfg.vocab_size:,}")
    print(f"  max context     {cfg.max_position_embeddings:,} tokens")
    print(f"  weights         {model.get_memory_footprint() / 2**20:.0f} MiB as {model.dtype}")
    print(f"  device          {model.device}")
    print("\nmodules (compare with your Module 1 model):")
    print(model)


if __name__ == "__main__":
    main()
