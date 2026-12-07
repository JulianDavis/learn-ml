"""Tables from results/results.jsonl.

    ./lab python -m asmlab.evalkit.report                    the results table
    ./lab python -m asmlab.evalkit.report --by kind          T1 accuracy by kind of variant
    ./lab python -m asmlab.evalkit.report --compare A B      is run A really better than run B?

Only the latest row for each (run name, task) is shown. --by accepts kind,
isa, compilers, o0, length. --compare takes two run names and uses the
learner's paired bootstrap on their stored raw outputs.
"""

from __future__ import annotations

import argparse
import json

from asmlab import paths
from asmlab.evalkit import datasets, score
from asmlab.evalkit.run import RESULTS


def latest() -> dict[tuple[str, str], dict]:
    rows: dict[tuple[str, str], dict] = {}
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            row = json.loads(line)
            rows[(row["name"], row["task"])] = row
    return rows


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _ci(pair: list[float]) -> str:
    return f"{100 * pair[0]:.1f} to {100 * pair[1]:.1f}"


def one_line(row: dict) -> str:
    m = row["metrics"]
    if row["task"] == "t1":
        return (f"{row['name']}  T1  n={m['n']}  accuracy {_pct(m['accuracy'])}% ({_ci(m['accuracy_ci'])})  "
                f"MCC {m['mcc']:+.3f}  AUROC {m['auroc']:.3f} ({m['auroc_ci'][0]:.3f} to {m['auroc_ci'][1]:.3f})")
    return (f"{row['name']}  T2  n={m['n']}  exact match {_pct(m['exact_match'])}% ({_ci(m['exact_match_ci'])})  "
            f"most frequent answer {_pct(m['majority_baseline'])}%  parse failures {_pct(m['parse_failures'])}%")


def table() -> str:
    rows = latest()
    out = []
    t1 = [r for (_, task), r in rows.items() if task == "t1"]
    if t1:
        out += ["T1, equivalence judgement (chance is 50%)", "",
                "| Run | Input | n | Accuracy % | 95% interval | MCC | AUROC | 95% interval | Said EQUIVALENT % | Verdict mass |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for r in t1:
            m = r["metrics"]
            mass = f"{m['verdict_mass']:.2f}" if "verdict_mass" in m else ""
            out.append(f"| {r['name']} | {r.get('input_format', 'asm')} | {m['n']} | {_pct(m['accuracy'])} | {_ci(m['accuracy_ci'])} | "
                       f"{m['mcc']:+.3f} | {m['auroc']:.3f} | {m['auroc_ci'][0]:.3f} to {m['auroc_ci'][1]:.3f} | "
                       f"{_pct(m['said_equivalent'])} | {mass} |")
        out.append("")
    t2 = [r for (_, task), r in rows.items() if task == "t2"]
    if t2:
        out += ["T2, output prediction", "",
                "| Run | Input | n | Exact match % | 95% interval | Most frequent answer % | Parse failures % |",
                "|---|---|---|---|---|---|---|"]
        for r in t2:
            m = r["metrics"]
            out.append(f"| {r['name']} | {r.get('input_format', 'asm')} | {m['n']} | {_pct(m['exact_match'])} | {_ci(m['exact_match_ci'])} | "
                       f"{_pct(m['majority_baseline'])} | {_pct(m['parse_failures'])} |")
        out.append("")
    return "\n".join(out) if out else "No results yet. Run: ./lab python -m asmlab.evalkit.run configs/eval/<file>.yaml"


def by_table(field: str) -> str:
    t1 = [r for (_, task), r in latest().items() if task == "t1"]
    if not t1:
        return "No T1 results yet."
    values = sorted({v for r in t1 for v in r["metrics"]["by"][field]})
    sizes = t1[0]["metrics"]["by"][field]
    out = [f"T1 accuracy % (AUROC) by {field}", "",
           "| Run | " + " | ".join(f"{v} (n={sizes[v]['n']})" for v in values) + " |",
           "|---|" + "---|" * len(values)]
    for r in t1:
        cells = [f"{_pct(r['metrics']['by'][field][v]['accuracy'])} ({r['metrics']['by'][field][v]['auroc']:.2f})"
                 for v in values]
        out.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def compare(name_a: str, name_b: str, n_boot: int = 2000) -> str:
    from modules.m04_eval import metrics

    rows = latest()
    a, b = rows[(name_a, "t1")], rows[(name_b, "t1")]
    if a["dataset_sha256"] != b["dataset_sha256"]:
        return "These runs used different datasets and cannot be compared."
    items, _ = datasets.load(a["dataset"], "t1")
    raw = {}
    for name, row in ((name_a, a), (name_b, b)):
        path = paths.runs_dir("eval") / row["raw"]
        raw[name] = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    labels = [1 if item["label"] == "EQUIVALENT" else 0 for item in items]
    scores_a = [raw[name_a][item["id"]]["p"] for item in items]
    scores_b = [raw[name_b][item["id"]]["p"] for item in items]
    preds_a = [1 if s >= score.THRESHOLD else 0 for s in scores_a]
    preds_b = [1 if s >= score.THRESHOLD else 0 for s in scores_b]
    out = [f"{name_a} minus {name_b}, T1, n={len(items)}, paired bootstrap, 95% interval", ""]
    for label, fn, va, vb in (("accuracy", metrics.accuracy, preds_a, preds_b),
                              ("AUROC", metrics.auroc, scores_a, scores_b)):
        diff, lo, hi = metrics.paired_bootstrap(fn, labels, va, vb, n_boot=n_boot)
        verdict = "a real difference" if lo > 0 or hi < 0 else "not distinguishable from no difference"
        out.append(f"{label}: {diff:+.3f}  ({lo:+.3f} to {hi:+.3f})  {verdict}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--by", choices=score.T1_SLICES)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()
    if args.compare:
        print(compare(*args.compare))
    elif args.by:
        print(by_table(args.by))
    else:
        print(table())


if __name__ == "__main__":
    main()
