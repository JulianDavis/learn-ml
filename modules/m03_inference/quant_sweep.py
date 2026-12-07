"""Quantise a real model with your own quantiser and watch it degrade. Supplied.

    ./lab python -m modules.m03_inference.quant_sweep

Uses your quant.py (step 6) and your greedy_cached (step 4). For each bit
width, every weight matrix in the model's 24 layers is replaced by its
quantised-and-restored version, and the model is scored on the same text.
Embeddings and the output layer are left alone.

Nothing is stored in fewer bits here: the weights go back into float32
after rounding. This measures the damage rounding does, which is the part
that matters. The "if stored" column is what the size would be.

Results are saved to ~/asm-lab-data/runs/m03/quant_sweep.json.
"""

from __future__ import annotations

import json

import torch

from asmlab import paths
from modules.m03_inference import inference as inf
from modules.m03_inference import quant
from modules.m03_inference.common import assembly_sample, load_model, load_tokenizer, loss_on_text

PROMPT = "int add(int a, int b) {\n    return"
BITS = (8, 6, 5, 4, 3)


def layer_weights(model) -> dict[str, torch.nn.Parameter]:
    return {
        name: module.weight
        for name, module in model.model.layers.named_modules()
        if isinstance(module, torch.nn.Linear)
    }


@torch.no_grad()
def main() -> None:
    tok = load_tokenizer()
    model = load_model(torch.float32)
    text = assembly_sample(20_000)
    ids = tok(PROMPT, return_tensors="pt").input_ids[0].to(model.device)

    weights = layer_weights(model)
    original = {name: w.detach().clone() for name, w in weights.items()}
    n_quant = sum(w.numel() for w in weights.values())
    n_total = sum(p.numel() for p in model.parameters())
    print(f"{len(weights)} weight matrices, {n_quant:,} of {n_total:,} parameters "
          f"({n_quant / n_total:.0%}) are quantised\n")

    def score(label: str, bits: int | None, scheme: str | None) -> dict:
        loss, _ = loss_on_text(model, tok, text)
        out = inf.greedy_cached(model, ids, 16)
        size = (n_total - n_quant) * 4 + n_quant * (bits or 32) / 8
        row = {"weights": label, "bits": bits, "scheme": scheme, "loss_per_token": loss,
               "size_mib_if_stored": size / 2**20, "sample": tok.decode(out[len(ids):])}
        print(f"{label:<22}{row['size_mib_if_stored']:>10.0f}{loss:>12.3f}   {row['sample']!r}")
        return row

    print(f"{'weights':<22}{'MiB if stored':>10}{'loss/token':>12}   continuation of {PROMPT!r}")
    rows = [score("float32 (original)", None, None)]
    for scheme, fn in (("one scale per tensor", quant.quantize), ("one scale per row", quant.quantize_rows)):
        print(f"-- {scheme}")
        for bits in BITS:
            for name, w in weights.items():
                w.copy_(quant.dequantize(*fn(original[name], bits)))
            rows.append(score(f"{bits}-bit", bits, scheme))
    for name, w in weights.items():
        w.copy_(original[name])

    out = paths.runs_dir("m03") / "quant_sweep.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
