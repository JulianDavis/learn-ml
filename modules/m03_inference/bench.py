"""Measure what precision, the cache and context length cost. Supplied.

    ./lab python -m modules.m03_inference.bench

Uses your greedy() and greedy_cached() from inference.py, so finish steps 1
to 4 first. Takes a few minutes. Results are printed and saved to
~/asm-lab-data/runs/m03/bench.json.

Three tables:
  1. The same model stored five ways: 32-bit, two 16-bit formats, and the
     8-bit and 4-bit schemes of the bitsandbytes library (the 4-bit one is
     what QLoRA fine-tuning uses in Module 7).
  2. Generation with and without the key-value cache.
  3. The cost of one forward pass as the context grows.
"""

from __future__ import annotations

import gc
import json
import logging
import time
import warnings

# Two libraries repeat one harmless notice thousands of times; keep the
# output readable.
logging.getLogger("bitsandbytes").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="triton")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, BitsAndBytesConfig  # noqa: E402

from asmlab import paths  # noqa: E402
from modules.m03_inference import inference as inf  # noqa: E402
from modules.m03_inference.common import (  # noqa: E402
    DEVICE, MODEL_ID, assembly_sample, load_model, load_tokenizer, loss_on_text,
)

PROMPT = (
    "/* Returns the number of set bits in x. */\n"
    "#include <stdint.h>\n\n"
    "int popcount(uint32_t x)\n{\n"
)


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def mib(n_bytes: int) -> float:
    return n_bytes / 2**20


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


def load_variant(name: str):
    if name == "float32":
        return load_model(torch.float32)
    if name == "float16":
        return load_model(torch.float16)
    if name == "bfloat16":
        return load_model(torch.bfloat16)
    if name == "8-bit (bitsandbytes)":
        cfg = BitsAndBytesConfig(load_in_8bit=True)
    else:
        cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=cfg, device_map={"": 0}
    ).eval()


def precision_table(tok, text: str) -> list[dict]:
    rows = []
    ids = tok(PROMPT, return_tensors="pt").input_ids[0].to(DEVICE)
    for name in ("float32", "float16", "bfloat16", "8-bit (bitsandbytes)", "4-bit nf4 (bitsandbytes)"):
        free()
        try:
            model = load_variant(name)
        except Exception as e:
            print(f"  skipping {name}: {type(e).__name__}: {str(e)[:100]}")
            continue
        inf.greedy_cached(model, ids, 8)  # warm up
        out, seconds = timed(lambda: inf.greedy_cached(model, ids, 64))
        per_token, per_char = loss_on_text(model, tok, text)
        rows.append({
            "weights": name,
            "weights_mib": mib(model.get_memory_footprint()),
            "peak_vram_mib": mib(torch.cuda.max_memory_allocated()),
            "tokens_per_second": (len(out) - len(ids)) / seconds,
            "loss_per_token": per_token,
            "loss_per_char": per_char,
            "sample": tok.decode(out[len(ids):][:40]),
        })
        del model
    return rows


def cache_table(tok, text: str) -> list[dict]:
    """Generate 32 tokens after prompts of growing length, both ways."""
    free()
    model = load_model(torch.float16)
    all_ids = tok(text, return_tensors="pt").input_ids[0].to(DEVICE)
    inf.greedy_cached(model, all_ids[:64], 4)
    rows = []
    for prompt_tokens in (100, 500, 2000):
        ids = all_ids[:prompt_tokens]
        slow, t_slow = timed(lambda: inf.greedy(model, ids, 32))
        fast, t_fast = timed(lambda: inf.greedy_cached(model, ids, 32))
        rows.append({
            "prompt_tokens": prompt_tokens, "new_tokens": 32,
            "uncached_seconds": t_slow, "cached_seconds": t_fast,
            "speedup": t_slow / t_fast, "same_output": slow.tolist() == fast.tolist(),
        })
    del model
    return rows


@torch.no_grad()
def context_table(tok, text: str) -> list[dict]:
    free()
    model = load_model(torch.float16)
    ids = tok(text, return_tensors="pt").input_ids[0].to(DEVICE)
    base = torch.cuda.memory_allocated()
    rows = []
    for n in (256, 1024, 4096):
        if len(ids) < n:
            break
        chunk = ids[None, :n]
        model(chunk)  # warm up at this size
        torch.cuda.reset_peak_memory_stats()
        _, seconds = timed(lambda: model(chunk))
        rows.append({
            "context_tokens": n, "seconds": seconds,
            "extra_vram_mib": mib(torch.cuda.max_memory_allocated() - base),
        })
    del model
    return rows


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("this benchmark needs the GPU")
    tok = load_tokenizer()
    text = assembly_sample(30_000)  # about 19,000 tokens for this tokenizer

    print("Table 1. One model, five ways of storing its weights")
    t1 = precision_table(tok, text[:20_000])
    print(f"{'weights':<26}{'weights MiB':>12}{'peak VRAM':>11}{'tok/s':>8}{'loss/token':>12}{'loss/char':>11}")
    for r in t1:
        print(f"{r['weights']:<26}{r['weights_mib']:>12.0f}{r['peak_vram_mib']:>11.0f}"
              f"{r['tokens_per_second']:>8.1f}{r['loss_per_token']:>12.3f}{r['loss_per_char']:>11.3f}")
    print("  loss is on ARM assembly from the library corpus; your Module 1 small model got 0.59 per char")
    for r in t1:
        print(f"  {r['weights']:<26}{r['sample']!r}")

    print("\nTable 2. 32 new tokens, with and without the key-value cache (float16)")
    t2 = cache_table(tok, text)
    print(f"{'prompt':>8}{'new':>6}{'uncached s':>12}{'cached s':>10}{'speedup':>9}{'same':>6}")
    for r in t2:
        print(f"{r['prompt_tokens']:>8}{r['new_tokens']:>6}{r['uncached_seconds']:>12.2f}"
              f"{r['cached_seconds']:>10.2f}{r['speedup']:>8.1f}x{str(r['same_output']):>6}")

    print("\nTable 3. One forward pass as the context grows (float16)")
    t3 = context_table(tok, text)
    print(f"{'context':>8}{'seconds':>10}{'extra VRAM MiB':>16}")
    for r in t3:
        print(f"{r['context_tokens']:>8}{r['seconds']:>10.3f}{r['extra_vram_mib']:>16.0f}")

    out = paths.runs_dir("m03") / "bench.json"
    out.write_text(json.dumps({"precision": t1, "cache": t2, "context": t3}, indent=2) + "\n")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
