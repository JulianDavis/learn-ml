"""Module 3, step 7: the measurements were run and came out sensibly.

Skipped until you have run:

    ./lab python -m modules.m03_inference.bench
    ./lab python -m modules.m03_inference.quant_sweep

Reference values from this machine are in BRIEF.md.
"""

import json

import pytest

from asmlab import paths


def load(name: str):
    path = paths.runs_dir("m03") / f"{name}.json"
    if not path.exists():
        pytest.skip(f"no run yet: ./lab python -m modules.m03_inference.{name}")
    return json.loads(path.read_text())


def test_step7_cache_gives_the_same_output_faster():
    rows = load("bench")["cache"]
    assert all(r["same_output"] for r in rows), "cached and uncached generation disagree"
    longest = max(rows, key=lambda r: r["prompt_tokens"])
    assert longest["speedup"] > 2.0, (
        f"only {longest['speedup']:.1f}x faster at a {longest['prompt_tokens']}-token prompt; "
        "is the cache really being reused?"
    )


def test_step7_half_precision_is_free():
    rows = {r["weights"]: r for r in load("bench")["precision"]}
    assert rows["float16"]["weights_mib"] < 0.55 * rows["float32"]["weights_mib"]
    assert abs(rows["float16"]["loss_per_token"] - rows["float32"]["loss_per_token"]) < 0.01


def test_step7_quantisation_sweep():
    rows = load("quant_sweep")
    original = rows[0]["loss_per_token"]
    by = {(r["scheme"], r["bits"]): r["loss_per_token"] for r in rows[1:]}
    assert abs(by[("one scale per row", 8)] - original) < 0.05, "8 bits should cost almost nothing"
    assert by[("one scale per row", 4)] < by[("one scale per tensor", 4)]
    assert by[("one scale per tensor", 3)] > original + 1.0, "3 bits with one scale should break the model"
