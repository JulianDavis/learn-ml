"""Measure what assembly costs in tokens. Supplied.

    ./lab python -m modules.m02_tokenisation.measure

Compares tokenizers and listing styles over every function in the library
corpus, and writes the numbers to ~/asm-lab-data/runs/m02/measure.json.

The first run downloads a few megabytes of tokenizer definitions from
Hugging Face (not the models), and trains two BPE vocabularies on the
corpus, which takes a minute or two. Both are cached.
"""

from __future__ import annotations

import json
import statistics

import numpy as np

from asmlab import paths
from asmlab.data.libcorpus import Function, iter_functions
from asmlab.listing.format import VARIANTS, count_instructions
from modules.m02_tokenisation.fast import cached_merges, fast_encode

# Tokenizers of real models, by Hugging Face repository. Edit freely: any
# repository with a tokenizer.json works. Ones that fail to load are skipped.
HF_TOKENIZERS = {
    "GPT-2": "openai-community/gpt2",
    "Qwen2.5-Coder": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "SmolLM2": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Phi-4-mini": "microsoft/Phi-4-mini-instruct",
    "DeepSeek-Coder": "deepseek-ai/deepseek-coder-1.3b-base",
}
BPE_VOCABS = (512, 2048)
BPE_TRAIN_BYTES = 500_000
BUDGETS = (1024, 2048, 4096)


def char_counter(texts: list[str]) -> list[int]:
    return [len(t) for t in texts]


def bpe_counter(merges):
    def count(texts: list[str]) -> list[int]:
        # Byte 0 never occurs in the corpus, so no merge contains it: it
        # works as a separator that survives encoding.
        ids = fast_encode(b"\x00".join(t.encode() for t in texts), merges)
        cuts = np.concatenate(([-1], np.flatnonzero(ids == 0), [len(ids)]))
        return (np.diff(cuts) - 1).tolist()

    return count


def hf_counter(repo: str):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained(repo)

    def count(texts: list[str]) -> list[int]:
        return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]

    return count


def load_tokenizers(functions: list[Function]) -> dict:
    counters = {"characters": char_counter}
    train_text = "\n".join(f.text() for f in functions if f.split == "train")
    sample = train_text.encode()[:BPE_TRAIN_BYTES]
    for size in BPE_VOCABS:
        print(f"BPE vocabulary of {size} (cached after the first run)...")
        merges = cached_merges(paths.runs_dir("m02") / f"merges_{size}.json", sample, size)
        counters[f"your BPE, {size}"] = bpe_counter(merges)
    for name, repo in HF_TOKENIZERS.items():
        try:
            counters[name] = hf_counter(repo)
        except Exception as e:  # network, gated repository, renamed model
            print(f"skipping {name} ({repo}): {type(e).__name__}: {str(e)[:80]}")
    return counters


def summarise(counts: list[int], n_insns: int) -> dict:
    out = {
        "tokens_per_instruction": sum(counts) / n_insns,
        "median_function": statistics.median(counts),
        "p90_function": float(np.percentile(counts, 90)),
    }
    for budget in BUDGETS:
        out[f"fits_{budget}"] = sum(c <= budget for c in counts) / len(counts)
        # Task T1 puts two functions in one prompt.
        out[f"pair_fits_{budget}"] = sum(c <= budget // 2 for c in counts) / len(counts)
    return out


def main() -> None:
    functions = list(iter_functions())
    n_insns = sum(count_instructions(list(f.insns)) for f in functions)
    print(f"{len(functions)} functions, {n_insns} instructions\n")
    counters = load_tokenizers(functions)

    results: dict[str, dict] = {}
    for style_name, style in VARIANTS.items():
        texts = [f.text(style) for f in functions]
        results[style_name] = {
            name: summarise(count(texts), n_insns) for name, count in counters.items()
        }

    print("\nTable 1. Tokenizers, default listing style")
    print(f"{'tokenizer':<18}{'tok/insn':>9}{'median fn':>11}{'p90 fn':>9}"
          + "".join(f"{'fits ' + str(b):>11}" for b in BUDGETS)
          + "".join(f"{'pair ' + str(b):>11}" for b in BUDGETS))
    for name, r in results["default"].items():
        print(f"{name:<18}{r['tokens_per_instruction']:>9.2f}{r['median_function']:>11.0f}"
              f"{r['p90_function']:>9.0f}"
              + "".join(f"{r[f'fits_{b}']:>11.1%}" for b in BUDGETS)
              + "".join(f"{r[f'pair_fits_{b}']:>11.1%}" for b in BUDGETS))

    print("\nTable 2. Tokens per instruction, by listing style")
    print(f"{'tokenizer':<18}" + "".join(f"{s:>17}" for s in VARIANTS))
    for name in counters:
        print(f"{name:<18}"
              + "".join(f"{results[s][name]['tokens_per_instruction']:>17.2f}" for s in VARIANTS))

    out = paths.runs_dir("m02") / "measure.json"
    out.write_text(json.dumps(
        {"functions": len(functions), "instructions": n_insns, "results": results}, indent=2) + "\n")
    print(f"\nsaved to {out}")
    print("'fits N': share of functions that fit in N tokens. "
          "'pair N': share that fit in N/2, so two fit in N (task T1).")


if __name__ == "__main__":
    main()
