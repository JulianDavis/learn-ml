"""Module 4, step 7: the pilot runs end to end and the controls behave.

Skipped until the runs exist:

    ./lab python -m asmlab.evalkit.run configs/eval/pilot_controls_*.yaml
    ./lab python -m asmlab.evalkit.run configs/eval/pilot_qwen05.yaml

Reference values from this machine are in BRIEF.md.
"""

import json

import pytest

from asmlab.evalkit import report
from asmlab.evalkit.run import RESULTS


def row(name: str, task: str) -> dict:
    rows = report.latest()
    if (name, task) not in rows:
        pytest.skip(f"no result for {name} yet; see the top of this file")
    return rows[(name, task)]


def test_step7_always_equivalent_scores_exactly_chance():
    m = row("always-equivalent", "t1")["metrics"]
    assert m["accuracy"] == 0.5
    assert m["mcc"] == 0.0
    assert m["auroc"] == 0.5
    assert m["said_equivalent"] == 1.0
    assert m["accuracy_ci"][0] < 0.5 < m["accuracy_ci"][1]


def test_step7_a_coin_stays_inside_its_interval():
    m = row("coin", "t1")["metrics"]
    assert 0.44 < m["accuracy"] < 0.56
    assert m["accuracy_ci"][0] < 0.5 < m["accuracy_ci"][1]
    assert m["auroc_ci"][0] < 0.5 < m["auroc_ci"][1]


def test_step7_text_similarity_is_near_chance():
    m = row("text-diff", "t1")["metrics"]
    assert 0.40 < m["auroc"] < 0.60, "listing similarity predicts the label: the task leaks"


def test_step7_a_real_model_ran_end_to_end():
    r = row("qwen2.5-coder-0.5b", "t1")
    m = r["metrics"]
    assert m["n"] >= 400 and m["too_long"] == 0
    assert m["accuracy_ci"][0] <= m["accuracy"] <= m["accuracy_ci"][1]
    assert m["auroc_ci"][0] <= m["auroc"] <= m["auroc_ci"][1]
    assert 0.0 < m["verdict_mass"] <= 1.0
    assert set(m["by"]) == {"kind", "isa", "compilers", "o0", "length"}
    assert r["dataset_sha256"] and r["config_hash"] and r["git"] and r["prompt"] == "t1-v1"


def test_step7_output_prediction_ran_and_reports_its_floor():
    m = row("qwen2.5-coder-0.5b", "t2")["metrics"]
    assert m["n"] >= 300
    assert 0.0 < m["majority_baseline"] < 0.35
    assert 0.0 <= m["parse_failures"] <= 1.0


def test_step7_every_result_line_is_complete():
    if not RESULTS.exists():
        pytest.skip("no results yet")
    for line in RESULTS.read_text().splitlines():
        r = json.loads(line)
        for key in ("time", "name", "task", "dataset_sha256", "prompt", "model", "seed",
                    "config_hash", "git", "raw", "metrics"):
            assert key in r, f"{key} missing from a results line"
