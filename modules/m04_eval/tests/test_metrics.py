"""Module 4, steps 1 to 4: the metric code, against values worked out by hand."""

import math
import time

import numpy as np
import pytest

from modules.m01_tiny_transformer.tests.helpers import names_used
from modules.m04_eval import metrics as M

# A small case to do on paper. Labels and predictions for ten items:
LABELS = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
PREDS = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]  # tp=3 fn=2 fp=1 tn=4


# --------------------------------------------------------------------- step 1

def test_step1_confusion():
    assert M.confusion(LABELS, PREDS) == (3, 1, 4, 2)
    assert all(type(x) is int for x in M.confusion(LABELS, PREDS))


def test_step1_confusion_takes_arrays():
    assert M.confusion(np.array(LABELS), np.array(PREDS)) == (3, 1, 4, 2)


def test_step1_accuracy():
    assert M.accuracy(LABELS, PREDS) == pytest.approx(0.7)
    assert M.accuracy([1, 0], [1, 0]) == 1.0
    assert M.accuracy([1, 0], [0, 1]) == 0.0


def test_step1_matthews_by_hand():
    # (3*4 - 1*2) / sqrt(4 * 5 * 5 * 6) = 10 / sqrt(600)
    assert M.matthews(LABELS, PREDS) == pytest.approx(10 / math.sqrt(600))


def test_step1_matthews_extremes():
    assert M.matthews([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert M.matthews([1, 1, 0, 0], [0, 0, 1, 1]) == pytest.approx(-1.0)


def test_step1_matthews_is_zero_for_a_constant_answer():
    assert M.matthews(LABELS, [1] * 10) == 0.0
    assert M.matthews(LABELS, [0] * 10) == 0.0
    assert M.matthews([1] * 10, PREDS) == 0.0


def test_step1_matthews_sees_through_an_unbalanced_set():
    # 95 positives, 5 negatives. Always answering 1 is 95% accurate and worthless.
    labels = [1] * 95 + [0] * 5
    assert M.accuracy(labels, [1] * 100) == pytest.approx(0.95)
    assert M.matthews(labels, [1] * 100) == 0.0


def test_step1_matthews_does_not_overflow():
    n = 200_000
    labels = np.array([1, 0] * n)
    assert M.matthews(labels, labels) == pytest.approx(1.0)


def test_step1_matthews_equals_pearson_correlation():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 500)
    preds = np.where(rng.random(500) < 0.7, labels, 1 - labels)
    assert M.matthews(labels, preds) == pytest.approx(np.corrcoef(labels, preds)[0, 1])


def test_step1_exact_match():
    assert M.exact_match([5, 0, -1, 7], [5, 0, 1, None]) == pytest.approx(0.5)
    assert M.exact_match([0, 0], [None, None]) == 0.0


def test_step1_majority_baseline():
    assert M.majority_baseline([0, 0, 0, 1, 2, 2, 7, 9, 9, 0]) == pytest.approx(0.4)
    assert M.majority_baseline([3]) == 1.0
    assert M.majority_baseline([-1, -1, 4]) == pytest.approx(2 / 3)


# --------------------------------------------------------------------- step 2

def test_step2_auroc_by_hand():
    # positives: 0.9 0.8 0.4   negatives: 0.7 0.3 0.2
    # pairs where the positive is higher: 0.9 beats 3, 0.8 beats 3, 0.4 beats 2 -> 8 of 9
    assert M.auroc([1, 1, 1, 0, 0, 0], [0.9, 0.8, 0.4, 0.7, 0.3, 0.2]) == pytest.approx(8 / 9)


def test_step2_auroc_extremes():
    assert M.auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert M.auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0


def test_step2_auroc_counts_ties_as_half():
    # positives: 0.5 0.5   negatives: 0.5 0.1 -> (0.5 + 1 + 0.5 + 1) / 4
    assert M.auroc([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.1]) == pytest.approx(0.75)


def test_step2_auroc_of_a_constant_score_is_half():
    assert M.auroc(LABELS, [1.0] * 10) == pytest.approx(0.5)


def test_step2_auroc_with_one_class_is_half():
    assert M.auroc([1, 1, 1], [0.1, 0.5, 0.9]) == 0.5
    assert M.auroc([0, 0, 0], [0.1, 0.5, 0.9]) == 0.5


def test_step2_auroc_ignores_the_scale_of_the_scores():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 300)
    scores = rng.normal(size=300) + labels
    a = M.auroc(labels, scores)
    assert M.auroc(labels, 1000 * scores - 7) == pytest.approx(a)
    assert M.auroc(labels, np.exp(scores)) == pytest.approx(a)
    assert M.auroc(labels, -scores) == pytest.approx(1 - a)


def test_step2_auroc_matches_counting_every_pair():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 2, 200)
    scores = rng.integers(0, 12, 200) / 12  # many ties
    pos, neg = scores[labels == 1], scores[labels == 0]
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    assert M.auroc(labels, scores) == pytest.approx(wins / (len(pos) * len(neg)))


def test_step2_auroc_is_fast_enough_for_the_bootstrap():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, 20_000)
    scores = rng.random(20_000)
    start = time.perf_counter()
    M.auroc(labels, scores)
    assert time.perf_counter() - start < 0.5, "too slow: use ranks or searchsorted, not a loop over pairs"


def test_step2_returns_python_floats():
    assert type(M.auroc(LABELS, np.linspace(0, 1, 10))) is float
    assert type(M.accuracy(np.array(LABELS), np.array(PREDS))) is float
    assert type(M.matthews(np.array(LABELS), np.array(PREDS))) is float


# --------------------------------------------------------------------- step 3

def test_step3_wilson_by_hand():
    # 70 of 100 at z = 1.96: centre 0.69260, half-width 0.08845
    lo, hi = M.wilson_interval(70, 100)
    assert lo == pytest.approx(0.60415, abs=2e-4)
    assert hi == pytest.approx(0.78105, abs=2e-4)


def test_step3_wilson_at_the_extremes():
    lo, hi = M.wilson_interval(0, 20)
    assert lo == pytest.approx(0.0, abs=1e-12)
    assert hi == pytest.approx(0.1611, abs=2e-4)
    lo, hi = M.wilson_interval(20, 20)
    assert lo == pytest.approx(0.8389, abs=2e-4)
    assert hi == pytest.approx(1.0, abs=1e-12)


def test_step3_wilson_narrows_with_more_data():
    widths = [M.wilson_interval(n // 2, n)[1] - M.wilson_interval(n // 2, n)[0] for n in (100, 400, 1600)]
    # four times the data, half the width
    assert widths[0] / widths[1] == pytest.approx(2.0, rel=0.03)
    assert widths[1] / widths[2] == pytest.approx(2.0, rel=0.03)


def test_step3_wilson_at_the_plan_test_size():
    # PLAN.md section 6: at 1000 items the interval is about plus or minus 3 points.
    lo, hi = M.wilson_interval(500, 1000)
    assert (hi - lo) / 2 == pytest.approx(0.031, abs=0.001)


def test_step3_wilson_z():
    assert M.wilson_interval(50, 100, z=0.0) == pytest.approx((0.5, 0.5))
    narrow, wide = M.wilson_interval(50, 100, z=1.0), M.wilson_interval(50, 100, z=2.58)
    assert wide[1] - wide[0] > narrow[1] - narrow[0]


def test_step3_wilson_rejects_no_data():
    with pytest.raises(ValueError):
        M.wilson_interval(0, 0)


# --------------------------------------------------------------------- step 4

def _noisy(n: int, p_correct: float, seed: int):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    preds = np.where(rng.random(n) < p_correct, labels, 1 - labels)
    return labels, preds


def test_step4_bootstrap_resamples_items_with_replacement():
    labels = np.arange(50)
    calls = []

    def spy(lab, val):
        calls.append((np.asarray(lab).copy(), np.asarray(val).copy()))
        return 0.0

    M.bootstrap_interval(spy, labels, labels * 10, n_boot=40)
    assert len(calls) == 40, "the metric is computed once per round"
    for lab, val in calls:
        assert len(lab) == 50, "each resample has as many items as the data"
        assert np.array_equal(val, lab * 10), "labels and values must be resampled together"
    assert any(len(set(lab.tolist())) < 50 for lab, _ in calls), "sample WITH replacement"
    assert len({tuple(lab.tolist()) for lab, _ in calls}) > 30, "every round needs a new resample"


def test_step4_bootstrap_agrees_with_wilson_for_accuracy():
    labels, preds = _noisy(400, 0.7, seed=0)
    k = int((labels == preds).sum())
    lo, hi = M.bootstrap_interval(M.accuracy, labels, preds, n_boot=2000)
    wlo, whi = M.wilson_interval(k, 400)
    assert lo < k / 400 < hi
    assert lo == pytest.approx(wlo, abs=0.015)
    assert hi == pytest.approx(whi, abs=0.015)


def test_step4_bootstrap_is_reproducible():
    labels, preds = _noisy(200, 0.6, seed=1)
    a = M.bootstrap_interval(M.accuracy, labels, preds, n_boot=300, seed=5)
    b = M.bootstrap_interval(M.accuracy, labels, preds, n_boot=300, seed=5)
    c = M.bootstrap_interval(M.accuracy, labels, preds, n_boot=300, seed=6)
    assert a == b
    assert a != c


def test_step4_bootstrap_level():
    labels, preds = _noisy(300, 0.6, seed=2)
    lo95, hi95 = M.bootstrap_interval(M.accuracy, labels, preds, level=0.95)
    lo50, hi50 = M.bootstrap_interval(M.accuracy, labels, preds, level=0.50)
    assert lo95 < lo50 < hi50 < hi95


def test_step4_bootstrap_works_for_auroc():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, 500)
    scores = rng.normal(size=500) + 0.8 * labels
    lo, hi = M.bootstrap_interval(M.auroc, labels, scores, n_boot=500)
    assert lo < M.auroc(labels, scores) < hi
    assert 0.02 < hi - lo < 0.12


def test_step4_paired_difference_of_a_model_with_itself_is_exactly_zero():
    labels, preds = _noisy(300, 0.7, seed=4)
    assert M.paired_bootstrap(M.accuracy, labels, preds, preds, n_boot=200) == (0.0, 0.0, 0.0), (
        "use the same resampled indexes for both models in each round"
    )


def test_step4_paired_bootstrap_sees_a_small_consistent_gain():
    # B is right on 60% of items. A is right on all of those and on 30 more.
    # Their separate intervals overlap heavily; the paired interval excludes 0.
    rng = np.random.default_rng(5)
    n = 500
    labels = rng.integers(0, 2, n)
    b_right = rng.random(n) < 0.6
    a_right = b_right.copy()
    a_right[np.flatnonzero(~b_right)[:30]] = True
    preds_a = np.where(a_right, labels, 1 - labels)
    preds_b = np.where(b_right, labels, 1 - labels)

    lo_a, _ = M.bootstrap_interval(M.accuracy, labels, preds_a)
    _, hi_b = M.bootstrap_interval(M.accuracy, labels, preds_b)
    assert lo_a < hi_b, "the two separate intervals overlap"

    diff, lo, hi = M.paired_bootstrap(M.accuracy, labels, preds_a, preds_b)
    assert diff == pytest.approx(0.06)
    assert 0 < lo < diff < hi, "but the paired interval does not contain 0"
    assert hi - lo < 0.06


def test_step4_paired_bootstrap_sign():
    labels, good = _noisy(400, 0.9, seed=6)
    _, bad = _noisy(400, 0.5, seed=6)
    diff, lo, hi = M.paired_bootstrap(M.accuracy, labels, good, bad)
    assert diff > 0 and lo > 0, "the result is A minus B"
    diff, lo, hi = M.paired_bootstrap(M.accuracy, labels, bad, good)
    assert diff < 0 and hi < 0


# ------------------------------------------------------------------ all steps

def test_written_by_hand():
    import inspect

    source = inspect.getsource(M)
    assert "sklearn" not in source and "scipy" not in source, "write the metrics with NumPy only"
    for fn in (M.confusion, M.accuracy, M.matthews, M.exact_match, M.majority_baseline, M.auroc,
               M.wilson_interval, M.bootstrap_interval, M.paired_bootstrap):
        used = names_used(fn)
        assert "NotImplementedError" not in used, f"{fn.__name__} is not implemented yet"
        assert not used & {"corrcoef", "roc_auc_score", "matthews_corrcoef"}, "write this by hand"
