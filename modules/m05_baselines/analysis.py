"""Module 5: three things the Module 4 table cannot tell you. You write these.

Module 4 ended with three loose ends (its questions 1 and 5):

- A model that says EQUIVALENT to everything scores 50% accuracy however
  good its ranking is, because the cut at 0.5 is in the wrong place for it.
  Steps 1 and 2 put the cut in the right place, honestly.
- The intervals treated 1,076 items as independent when they come from 74
  functions. Step 3 resamples functions.
- Nothing said whether a model's 0.8 means 80%. Step 4 measures that. It
  matters in Module 8, where a student is trained on a teacher's
  probabilities.

Conventions as in Module 4: a label is 1 (EQUIVALENT) or 0 (DIFFERENT); a
score or probability is a float, higher meaning "more likely 1". `groups`
gives, for each item, the name of the function it was made from. Inputs are
plain sequences; convert with np.asarray. NumPy only: no scikit-learn or
SciPy (the tests check). You may use your own Module 4 code:

    from modules.m04_eval import metrics

Run the tests for one step with:
    ./lab pytest modules/m05_baselines -k step1
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

# --------------------------------------------------------------------- step 1


def best_threshold(labels: Sequence[int], scores: Sequence[float]) -> float:
    """The cut on the score that gives the highest accuracy on these items.

    An item is predicted 1 when its score is at or above the threshold.

    Candidates: every distinct score value, and float("inf"). The lowest
    score as threshold means "answer 1 to everything"; inf means "answer 0
    to everything"; nothing between two neighbouring score values can do
    better than the upper one of them, so these candidates are enough.

    Return the candidate with the highest accuracy. If several tie, return
    the lowest of them.

    A loop over the candidates is fine here (a thousand items). If you want
    the fast version: sort by score, and the accuracy at each candidate
    follows from two running counts.
    """
    raise NotImplementedError  # TODO step 1


# --------------------------------------------------------------------- step 2


def group_split(groups: Sequence[str], fraction: float = 0.5, seed: int = 0) -> np.ndarray:
    """Split items into two sides so that no group is on both.

    Returns a boolean array, one entry per item: True for the first side
    (call it "dev"), False for the second ("held-out").

    Do it exactly this way, so that your numbers match the reference:

        names = sorted distinct values in groups
        order = np.random.default_rng(seed).permutation(len(names))
        the first round(fraction * len(names)) names in that order are dev

    Why by group: the 1,076 items come from 74 functions. Split by item and
    nearly every held-out item has a sibling from the same function on the
    dev side; whatever is chosen on dev has then already seen the held-out
    functions.
    """
    raise NotImplementedError  # TODO step 2


def held_out_accuracy(
    labels: Sequence[int], scores: Sequence[float], groups: Sequence[str], seed: int = 0
) -> tuple[float, float, float]:
    """Accuracy at a threshold that was chosen on other functions.

    Split with group_split(groups, 0.5, seed). Choose the threshold with
    best_threshold on the dev side only. Apply it to both sides.

    Returns (threshold, accuracy on dev, accuracy on held-out).

    The dev accuracy is the best that any threshold can do on those items,
    so it flatters. The held-out accuracy is the honest number.
    """
    raise NotImplementedError  # TODO step 2


# --------------------------------------------------------------------- step 3


def cluster_bootstrap_interval(
    metric: Callable[[np.ndarray, np.ndarray], float],
    labels: Sequence,
    values: Sequence,
    groups: Sequence[str],
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Confidence interval by resampling groups of items, not items.

    Module 4's bootstrap asked: what if a different thousand items had been
    drawn? But the items were not drawn one by one. Functions were written,
    and each function brought all its items with it. The honest question is:
    what if a different 74 functions had been written?

    With k distinct groups, repeat n_boot times:
        draw k groups at random WITH replacement
        take every item of every drawn group (a group drawn twice
        contributes all its items twice)
        compute metric(labels[those items], values[those items])

    The interval is the middle `level` of those n_boot numbers, as before.

    Pass the metric NumPy arrays: labels = np.asarray(labels), values =
    np.asarray(values), indexed with an integer index array. `values` may
    have more than one column (one row per item); indexing the rows with
    values[idx] keeps that working, and lets a metric compare two models on
    the same resampled items.

    Use rng = np.random.default_rng(seed). Build the list of item indexes
    for each group once, outside the loop.

    Returns (low, high).
    """
    raise NotImplementedError  # TODO step 3


# --------------------------------------------------------------------- step 4


def calibration_table(
    labels: Sequence[int], probs: Sequence[float], bins: int = 10
) -> list[tuple[float, float, int]]:
    """How often is the model right when it says 0.8?

    Cut [0, 1] into `bins` equal-width bins. Bin i holds the probabilities
    p with i/bins <= p < (i+1)/bins; p = 1.0 goes in the last bin.

    For each bin that holds at least one item, in order of increasing p:

        (mean probability in the bin, fraction of its items with label 1, number of items)

    For a calibrated model the first two are close in every bin: of all the
    items it gives about 0.8, about 80% are 1.
    """
    raise NotImplementedError  # TODO step 4


def expected_calibration_error(labels: Sequence[int], probs: Sequence[float], bins: int = 10) -> float:
    """One number for the table above: the average gap between what the
    model says and what happens, weighted by how many items are in each bin.

        sum over bins of  (items in bin / all items) * |mean probability - fraction with label 1|

    0 is perfectly calibrated. A model that says 0.75 for everything on a
    balanced test scores 0.25.
    """
    raise NotImplementedError  # TODO step 4
