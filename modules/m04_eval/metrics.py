"""Module 4: the numbers every later result is reported in. You write these.

Conventions used throughout:

- A label is 1 (EQUIVALENT, the positive class) or 0 (DIFFERENT).
- A prediction is 1 or 0. A score is a float; higher means "more likely 1".
- Inputs are plain sequences (lists, tuples, NumPy arrays). Convert with
  np.asarray as needed. Return plain Python floats and ints.

Write the arithmetic yourself with NumPy. Do not import scikit-learn or
SciPy here: the tests check.

Run the tests for one step with:
    ./lab pytest modules/m04_eval -k step1
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

# --------------------------------------------------------------------- step 1


def confusion(labels: Sequence[int], preds: Sequence[int]) -> tuple[int, int, int, int]:
    """Counts of the four outcomes, as (tp, fp, tn, fn).

    tp: label 1, predicted 1      fp: label 0, predicted 1
    tn: label 0, predicted 0      fn: label 1, predicted 0
    """
    raise NotImplementedError  # TODO step 1


def accuracy(labels: Sequence[int], preds: Sequence[int]) -> float:
    """Fraction of predictions that equal their label."""
    raise NotImplementedError  # TODO step 1


def matthews(labels: Sequence[int], preds: Sequence[int]) -> float:
    """Matthews correlation coefficient, from -1 to +1.

        (tp*tn - fp*fn) / sqrt((tp+fp) * (tp+fn) * (tn+fp) * (tn+fn))

    It is the ordinary correlation between the label and the prediction.
    0 means the predictions carry no information about the labels, +1 means
    perfect, -1 means perfectly inverted. Unlike accuracy it cannot be made
    to look good by always giving the commoner answer.

    If any of the four sums in the denominator is zero (the model only ever
    gave one answer, or the data has only one class), return 0.0.

    The products get large: do the arithmetic in Python ints or floats, not
    in a fixed-width NumPy integer type that can overflow.
    """
    raise NotImplementedError  # TODO step 1


def exact_match(truths: Sequence[int], answers: Sequence[int | None]) -> float:
    """Fraction of answers equal to the truth. An answer of None is a parse
    failure and counts as wrong."""
    raise NotImplementedError  # TODO step 1


def majority_baseline(truths: Sequence[int]) -> float:
    """The exact-match score of a "model" that gives the single most common
    truth as its answer to every item.

    This is the floor for output prediction. If 30% of the answers are 0,
    then 30% is what knowing nothing scores, and a model at 32% has shown
    almost nothing.
    """
    raise NotImplementedError  # TODO step 1


# --------------------------------------------------------------------- step 2


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve.

    The useful definition: pick one positive item and one negative item at
    random. AUROC is the probability that the positive one has the higher
    score, counting a tie as half.

    0.5 is no information, 1.0 is perfect ranking, and below 0.5 means the
    scores point the wrong way. It does not depend on any threshold, so it
    still sees skill in a model that is biased toward one answer.

    If either class is absent, return 0.5.

    This is called a thousand times inside the bootstrap, on about a
    thousand items each time, so comparing every positive with every
    negative in Python loops is far too slow. Two ways that work:

    - Ranks. Sort the scores and give each its rank (1 = lowest); items with
      equal scores all get the average of the ranks they occupy. Then
          AUROC = (sum of the positives' ranks - P*(P+1)/2) / (P*N)
      where P and N are the numbers of positives and negatives.
      np.unique(scores, return_inverse=True, return_counts=True) gives what
      is needed for the tied ranks.
    - Or sort the negatives' scores once, and for each positive score count
      the negatives below it and equal to it with np.searchsorted
      (side="left" and side="right").
    """
    raise NotImplementedError  # TODO step 2


# --------------------------------------------------------------------- step 3


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Confidence interval for a proportion (the Wilson score interval).

    You observed `successes` out of `n`. With p = successes / n:

        centre = (p + z*z/(2n)) / (1 + z*z/n)
        half   = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
        interval = (centre - half, centre + half)

    z = 1.96 gives a 95% interval. Unlike the textbook p +/- z*sqrt(p(1-p)/n)
    it behaves at the extremes: 0 correct out of 20 gives (0, 0.16), not
    (0, 0).

    Returns (low, high). Raise ValueError if n is 0.
    """
    raise NotImplementedError  # TODO step 3


# --------------------------------------------------------------------- step 4


def bootstrap_interval(
    metric: Callable[[Sequence, Sequence], float],
    labels: Sequence,
    values: Sequence,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Confidence interval for any metric, by resampling the test items.

    The test set is a sample of the items you could have tested on. To see
    how much the score depends on which items happened to be in it, pretend
    the test set is the whole population and draw new test sets from it:

    repeat n_boot times:
        draw n indexes from 0..n-1 at random WITH replacement
        (n is the number of items; some items appear twice, some not at all)
        compute metric(labels[those indexes], values[those indexes])

    The interval is the middle `level` of those n_boot numbers: for 95%,
    from their 2.5th percentile to their 97.5th (np.percentile).

    `values` is whatever the metric takes as its second argument:
    predictions for accuracy, scores for auroc.

    Use rng = np.random.default_rng(seed) for the random draws, so the same
    seed gives the same interval.

    Returns (low, high).
    """
    raise NotImplementedError  # TODO step 4


def paired_bootstrap(
    metric: Callable[[Sequence, Sequence], float],
    labels: Sequence,
    values_a: Sequence,
    values_b: Sequence,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Is model A better than model B on these items, beyond luck?

    Both models were run on the same items. The question is about the
    difference  metric(labels, values_a) - metric(labels, values_b).

    Resample as in bootstrap_interval, but use the SAME indexes for both
    models in each round, and record the difference:

        metric(labels[idx], values_a[idx]) - metric(labels[idx], values_b[idx])

    Using the same items for both is what makes this "paired". An item that
    is hard for everyone pulls both scores down together and cancels out of
    the difference, so the interval on the difference is much narrower than
    you would guess from the two models' separate intervals.

    Returns (difference on the full data, low, high). If the interval does
    not contain 0, the difference is unlikely to be luck.
    """
    raise NotImplementedError  # TODO step 4
