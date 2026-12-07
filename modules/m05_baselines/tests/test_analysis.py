"""Module 5, steps 1 to 4: thresholds, splits by function, resampling by
function, calibration. Expected values are worked out by hand in the comments."""

import numpy as np
import pytest

from modules.m01_tiny_transformer.tests.helpers import names_used
from modules.m05_baselines import analysis as A


def accuracy(labels, preds):
    return float((np.asarray(labels) == np.asarray(preds)).mean())


def accuracy_at(labels, scores, threshold):
    return accuracy(labels, np.asarray(scores) >= threshold)


# --------------------------------------------------------------------- step 1

def test_step1_best_threshold_by_hand():
    labels = [0, 0, 1, 0, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    # threshold: 0.1  0.2  0.3  0.4  0.5  0.6  inf
    # correct:    3    4    5    4    5    4    3     -> 0.3 and 0.5 tie; the lower wins
    assert A.best_threshold(labels, scores) == pytest.approx(0.3)


def test_step1_best_threshold_rescues_a_biased_model():
    # Every score is above 0.5, so at 0.5 this model says 1 to everything
    # and scores 50%. Its ranking is perfect.
    scores = [0.66, 0.70, 0.71, 0.74, 0.78, 0.80, 0.81, 0.84]
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    assert accuracy_at(labels, scores, 0.5) == 0.5
    t = A.best_threshold(labels, scores)
    assert t == pytest.approx(0.78)
    assert accuracy_at(labels, scores, t) == 1.0


def test_step1_best_threshold_can_be_answer_zero_to_everything():
    assert A.best_threshold([1, 0, 0, 0], [0.7, 0.7, 0.7, 0.7]) == float("inf")


def test_step1_best_threshold_tie_goes_to_the_lowest():
    # One score value. Threshold 0.7 says 1 to all (2 of 4), inf says 0 to all (2 of 4).
    assert A.best_threshold([1, 1, 0, 0], [0.7, 0.7, 0.7, 0.7]) == pytest.approx(0.7)


def test_step1_best_threshold_handles_repeated_scores_and_any_order():
    labels = [1, 0, 1, 0, 0, 1, 1, 0]
    scores = [0.9, 0.2, 0.6, 0.6, 0.2, 0.9, 0.6, 0.1]
    # correct at 0.1: 4   0.2: 5   0.6: 7   0.9: 6   inf: 4
    assert A.best_threshold(labels, scores) == pytest.approx(0.6)
    assert A.best_threshold(np.array(labels), np.array(scores)) == pytest.approx(0.6)


def test_step1_best_threshold_is_never_beaten():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 600)
    scores = np.round(rng.normal(size=600) + 0.7 * labels, 2)
    t = A.best_threshold(labels, scores)
    assert type(t) is float
    assert t == float("inf") or t in set(scores.tolist()), "the threshold is one of the scores, or inf"
    best = accuracy_at(labels, scores, t)
    for other in np.linspace(scores.min() - 1, scores.max() + 1, 400):
        assert accuracy_at(labels, scores, other) <= best + 1e-12


# --------------------------------------------------------------------- step 2

GROUPS = ["f%02d" % (i // 5) for i in range(100)]  # 20 functions, 5 items each


def test_step2_group_split_keeps_groups_whole():
    dev = A.group_split(GROUPS, 0.5, seed=0)
    assert isinstance(dev, np.ndarray) and dev.dtype == bool and dev.shape == (100,)
    groups = np.array(GROUPS)
    for name in set(GROUPS):
        side = dev[groups == name]
        assert side.all() or not side.any(), f"{name} is on both sides"


def test_step2_group_split_counts_groups_not_items():
    groups = ["big"] * 50 + ["a", "b", "c"]
    for seed in range(5):
        dev = A.group_split(groups, 0.5, seed=seed)
        assert len({g for g, d in zip(groups, dev) if d}) == 2, "half of 4 groups, whatever their sizes"
    dev = A.group_split(GROUPS, 0.25, seed=0)
    assert len({g for g, d in zip(GROUPS, dev) if d}) == 5


def test_step2_group_split_depends_on_the_seed_only():
    a = A.group_split(GROUPS, 0.5, seed=3)
    b = A.group_split(GROUPS, 0.5, seed=3)
    assert np.array_equal(a, b)
    assert any(not np.array_equal(a, A.group_split(GROUPS, 0.5, seed=s)) for s in (4, 5, 6))
    # The same functions land on the dev side whatever order the items are in.
    shuffled = list(np.random.default_rng(0).permutation(GROUPS))
    dev_names = {g for g, d in zip(GROUPS, a) if d}
    assert {g for g, d in zip(shuffled, A.group_split(shuffled, 0.5, seed=3)) if d} == dev_names


def test_step2_held_out_accuracy_on_a_biased_but_perfect_ranker():
    # Each function: four items, scores all above 0.5, perfectly ranked.
    labels = [0, 0, 1, 1] * 20
    scores = [0.66, 0.70, 0.78, 0.82] * 20
    groups = [f"f{i // 4}" for i in range(80)]
    assert accuracy_at(labels, scores, 0.5) == 0.5
    t, dev_acc, held_acc = A.held_out_accuracy(labels, scores, groups, seed=0)
    assert t == pytest.approx(0.78)
    assert dev_acc == 1.0 and held_acc == 1.0


def test_step2_held_out_accuracy_chooses_on_dev_only():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 400)
    scores = rng.normal(size=400) + 0.5 * labels
    groups = np.array([f"f{i % 40}" for i in range(400)])
    t, dev_acc, held_acc = A.held_out_accuracy(labels, scores, groups, seed=2)
    dev = A.group_split(groups, 0.5, seed=2)
    assert t == A.best_threshold(labels[dev], scores[dev])
    assert dev_acc == pytest.approx(accuracy_at(labels[dev], scores[dev], t))
    assert held_acc == pytest.approx(accuracy_at(labels[~dev], scores[~dev], t))


def test_step2_the_dev_number_flatters_and_the_held_out_number_does_not():
    # Scores that have nothing to do with the labels. The truth is 50%.
    rng = np.random.default_rng(2)
    groups = [f"f{i % 40}" for i in range(400)]
    dev_accs, held_accs = [], []
    for seed in range(40):
        labels = rng.integers(0, 2, 400)
        scores = rng.random(400)
        _, d, h = A.held_out_accuracy(labels, scores, groups, seed=seed)
        dev_accs.append(d)
        held_accs.append(h)
    assert np.mean(dev_accs) > 0.53, "the best threshold on 200 random items looks better than chance"
    assert abs(np.mean(held_accs) - 0.5) < 0.02, "on functions it was not chosen on, it is chance again"


# --------------------------------------------------------------------- step 3

def test_step3_cluster_bootstrap_draws_whole_groups():
    sizes = [1, 2, 3, 4, 10]
    groups = np.repeat([f"g{i}" for i in range(5)], sizes)
    item = np.arange(20)
    group_of_item = np.repeat(np.arange(5), sizes)
    calls = []

    def spy(lab, val):
        calls.append((np.asarray(lab).copy(), np.asarray(val).copy()))
        return 0.0

    A.cluster_bootstrap_interval(spy, item, group_of_item, groups, n_boot=60)
    assert len(calls) == 60, "the metric is computed once per round"
    lengths = set()
    for lab, val in calls:
        assert np.array_equal(group_of_item[lab], val), "labels and values must be resampled together"
        total = 0
        for g, size in enumerate(sizes):
            members = np.flatnonzero(group_of_item == g)
            counts = [(lab == m).sum() for m in members]
            assert len(set(counts)) == 1, "a drawn group brings all its items, each the same number of times"
            total += counts[0]
        assert total == 5, "draw as many groups as there are groups"
        lengths.add(len(lab))
    assert len(lengths) > 1, "with unequal groups the resamples differ in size"


def test_step3_groups_of_one_item_behave_like_the_item_bootstrap():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, 400)
    preds = np.where(rng.random(400) < 0.7, labels, 1 - labels)
    p = accuracy(labels, preds)
    half = 1.96 * (p * (1 - p) / 400) ** 0.5
    lo, hi = A.cluster_bootstrap_interval(accuracy, labels, preds, [f"g{i}" for i in range(400)], n_boot=2000)
    assert lo == pytest.approx(p - half, abs=0.015)
    assert hi == pytest.approx(p + half, abs=0.015)


def test_step3_correlated_items_give_a_much_wider_interval():
    # 20 functions, 20 items each. A function is either all right or all
    # wrong: 12 right, 8 wrong. That is 20 independent facts, not 400.
    right = np.repeat([1] * 12 + [0] * 8, 20)
    labels = np.ones(400, dtype=int)
    groups = np.repeat([f"f{i}" for i in range(20)], 20)
    lo, hi = A.cluster_bootstrap_interval(accuracy, labels, right, groups, n_boot=2000)
    assert lo < 0.6 < hi
    # 400 independent items would give about 0.55 to 0.65. Twenty functions
    # give about 0.6 +/- 1.96 * sqrt(0.6 * 0.4 / 20) = 0.39 to 0.81.
    assert 0.30 < hi - lo < 0.52


def test_step3_cluster_bootstrap_is_reproducible_and_respects_level():
    rng = np.random.default_rng(4)
    labels = rng.integers(0, 2, 300)
    preds = np.where(rng.random(300) < 0.6, labels, 1 - labels)
    groups = [f"f{i % 30}" for i in range(300)]
    a = A.cluster_bootstrap_interval(accuracy, labels, preds, groups, n_boot=300, seed=5)
    b = A.cluster_bootstrap_interval(accuracy, labels, preds, groups, n_boot=300, seed=5)
    c = A.cluster_bootstrap_interval(accuracy, labels, preds, groups, n_boot=300, seed=6)
    assert a == b and a != c
    assert all(type(x) is float for x in a)
    lo95, hi95 = A.cluster_bootstrap_interval(accuracy, labels, preds, groups, level=0.95)
    lo50, hi50 = A.cluster_bootstrap_interval(accuracy, labels, preds, groups, level=0.50)
    assert lo95 < lo50 < hi50 < hi95


def test_step3_values_may_have_two_columns_for_a_paired_comparison():
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 2, 200)
    one = np.where(rng.random(200) < 0.8, labels, 1 - labels)
    groups = [f"f{i % 20}" for i in range(200)]

    def gap(lab, val):
        return accuracy(lab, val[:, 0]) - accuracy(lab, val[:, 1])

    same = np.stack([one, one], axis=1)
    assert A.cluster_bootstrap_interval(gap, labels, same, groups, n_boot=100) == (0.0, 0.0)
    worse = np.where(rng.random(200) < 0.5, labels, 1 - labels)
    lo, hi = A.cluster_bootstrap_interval(gap, labels, np.stack([one, worse], axis=1), groups, n_boot=500)
    assert lo > 0, "the first column is clearly better on the same resampled items"


# --------------------------------------------------------------------- step 4

PROBS = [0.05, 0.15, 0.15, 0.85, 0.85, 0.85, 0.85, 0.95]
LABELS = [0, 0, 1, 1, 1, 1, 0, 1]


def test_step4_calibration_table_by_hand():
    table = A.calibration_table(LABELS, PROBS, bins=10)
    expected = [(0.05, 0.0, 1), (0.15, 0.5, 2), (0.85, 0.75, 4), (0.95, 1.0, 1)]
    assert len(table) == 4, "bins with no items are left out"
    for (mean_p, frac, count), (e_p, e_frac, e_count) in zip(table, expected):
        assert mean_p == pytest.approx(e_p)
        assert frac == pytest.approx(e_frac)
        assert count == e_count and type(count) is int


def test_step4_calibration_table_edges_and_bin_count():
    table = A.calibration_table([0, 1, 1], [0.0, 1.0, 0.99], bins=10)
    assert [row[2] for row in table] == [1, 2], "p = 1.0 belongs to the last bin"
    table = A.calibration_table(LABELS, PROBS, bins=2)
    # below 0.5: 0.05 0.15 0.15 (one of three is 1); from 0.5: five items, four are 1
    assert table[0] == (pytest.approx(0.35 / 3), pytest.approx(1 / 3), 3)
    assert table[1] == (pytest.approx(4.35 / 5), pytest.approx(0.8), 5)


def test_step4_ece_by_hand():
    # 1/8 * |0.05 - 0| + 2/8 * |0.15 - 0.5| + 4/8 * |0.85 - 0.75| + 1/8 * |0.95 - 1|
    assert A.expected_calibration_error(LABELS, PROBS) == pytest.approx(0.15)
    assert type(A.expected_calibration_error(LABELS, PROBS)) is float


def test_step4_ece_of_a_model_that_always_says_the_same_thing():
    labels = [1, 0] * 50
    assert A.expected_calibration_error(labels, [0.75] * 100) == pytest.approx(0.25)
    assert A.expected_calibration_error(labels, [0.5] * 100) == pytest.approx(0.0), (
        "saying 0.5 to everything on a balanced test is perfectly calibrated, and useless"
    )


def test_step4_ece_separates_calibrated_from_overconfident():
    rng = np.random.default_rng(6)
    p = rng.random(20000)
    honest = (rng.random(20000) < p).astype(int)
    assert A.expected_calibration_error(honest, p) < 0.02
    # The same confidence, but the truth is much closer to a coin.
    muted = (rng.random(20000) < 0.5 + 0.3 * (p - 0.5)).astype(int)
    assert A.expected_calibration_error(muted, p) > 0.12


# ------------------------------------------------------------------ all steps

def test_written_by_hand():
    import inspect

    source = inspect.getsource(A)
    assert "sklearn" not in source and "scipy" not in source, "NumPy only"
    for fn in (A.best_threshold, A.group_split, A.held_out_accuracy, A.cluster_bootstrap_interval,
               A.calibration_table, A.expected_calibration_error):
        used = names_used(fn)
        assert "NotImplementedError" not in used, f"{fn.__name__} is not implemented yet"
        assert not used & {"calibration_curve", "GroupShuffleSplit", "GroupKFold", "roc_curve"}, "write this by hand"
