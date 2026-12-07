"""Turn raw outputs into the numbers that go in the results table.

All the arithmetic is the learner's, from modules/m04_eval/metrics.py. This
file only decides which numbers to compute and how to slice them.
"""

from __future__ import annotations

from asmlab.evalkit import prompts

T1_SLICES = ("kind", "isa", "compilers", "o0", "length")
T2_SLICES = ("isa", "o0", "length", "has_buffer")
THRESHOLD = 0.5  # p at or above this is read as EQUIVALENT


def _t1_arrays(items: list[dict], outputs: list[dict]):
    labels = [1 if item["label"] == prompts.VERDICTS[0] else 0 for item in items]
    scores = [o["p"] for o in outputs]
    preds = [1 if s >= THRESHOLD else 0 for s in scores]
    return labels, scores, preds


def score_t1(items: list[dict], outputs: list[dict], seed: int = 0, n_boot: int = 1000) -> dict:
    from modules.m04_eval import metrics

    labels, scores, preds = _t1_arrays(items, outputs)
    n = len(items)
    correct = sum(int(a == b) for a, b in zip(labels, preds))
    masses = [o["mass"] for o in outputs if "mass" in o]
    out = {
        "n": n,
        "accuracy": metrics.accuracy(labels, preds),
        "accuracy_ci": list(metrics.wilson_interval(correct, n)),
        "mcc": metrics.matthews(labels, preds),
        "auroc": metrics.auroc(labels, scores),
        "auroc_ci": list(metrics.bootstrap_interval(metrics.auroc, labels, scores, n_boot=n_boot, seed=seed)),
        "said_equivalent": sum(preds) / n,
        "too_long": sum(1 for o in outputs if o.get("too_long")),
    }
    if masses:
        out["verdict_mass"] = sum(masses) / len(masses)
    out["by"] = {}
    for field in T1_SLICES:
        groups: dict[str, list[int]] = {}
        for i, item in enumerate(items):
            groups.setdefault(str(item[field]), []).append(i)
        out["by"][field] = {
            value: {
                "n": len(idx),
                "accuracy": metrics.accuracy([labels[i] for i in idx], [preds[i] for i in idx]),
                "auroc": metrics.auroc([labels[i] for i in idx], [scores[i] for i in idx]),
            }
            for value, idx in sorted(groups.items())
        }
    return out


def score_t2(items: list[dict], outputs: list[str]) -> dict:
    from modules.m04_eval import metrics

    truths = [item["answer"] for item in items]
    answers = [prompts.parse_int(text) for text in outputs]
    n = len(items)
    correct = sum(int(a == t) for a, t in zip(answers, truths))
    out = {
        "n": n,
        "exact_match": metrics.exact_match(truths, answers),
        "exact_match_ci": list(metrics.wilson_interval(correct, n)),
        "majority_baseline": metrics.majority_baseline(truths),
        "parse_failures": sum(a is None for a in answers) / n,
        "by": {},
    }
    for field in T2_SLICES:
        groups: dict[str, list[int]] = {}
        for i, item in enumerate(items):
            groups.setdefault(str(item[field]), []).append(i)
        out["by"][field] = {
            value: {"n": len(idx),
                    "exact_match": metrics.exact_match([truths[i] for i in idx], [answers[i] for i in idx])}
            for value, idx in sorted(groups.items())
        }
    return out
