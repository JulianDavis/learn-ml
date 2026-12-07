"""Run one evaluation from a config file.

    ./lab python -m asmlab.evalkit.run configs/eval/pilot_qwen05.yaml

For each task in the config: load the frozen dataset, ask the model, store
every raw output under ~/asm-lab-data/runs/eval/, score, and append one line
to results/results.jsonl. That line holds what is needed to say exactly what
was measured: config hash, git commit, dataset hash, prompt version, seed.

A result that is not in results/results.jsonl does not exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import yaml

from asmlab import paths
from asmlab.evalkit import datasets, models, prompts, score

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "results.jsonl"


def _git_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD") or "none"
    return commit + ("+uncommitted" if git("status", "--porcelain") else "")


def run(config_path: Path, on_row=None) -> list[dict]:
    """Run every task and input format of one config. `on_row` is called
    with each result line as soon as it is written."""
    config = yaml.safe_load(Path(config_path).read_text())
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    seed = config.get("seed", 0)
    # `input_format: decomp` runs one format under the config's name.
    # `input_formats: [asm, decomp, both]` runs several with the model loaded
    # once; the runs are named <name>, <name>-decomp, <name>-both.
    several = "input_formats" in config
    formats = config["input_formats"] if several else [config.get("input_format", "asm")]
    for input_format in formats:
        if input_format not in prompts.FORMATS:
            raise ValueError(f"input format must be one of {prompts.FORMATS}")
    model = models.make(config["model"])
    rows = []
    for input_format in formats:
        name = config["name"] + (f"-{input_format}" if several and input_format != "asm" else "")
        rows += _run_format(config, config_path, config_hash, name, input_format, model, seed, on_row)
    return rows


def _run_format(config: dict, config_path: Path, config_hash: str, name: str, input_format: str,
                model, seed: int, on_row) -> list[dict]:
    rows = []
    uses_decomp = input_format != "asm"
    for task in config["tasks"]:
        items, sha = datasets.load(config["dataset"], task, with_decomp=uses_decomp)
        started = time.time()
        if task == "t1":
            outputs = model.judge(items, input_format)
            metrics = score.score_t1(items, outputs, seed=seed)
            raw = [{"id": item["id"], "label": item["label"], **o} for item, o in zip(items, outputs)]
        else:
            outputs = model.predict(items, input_format)
            metrics = score.score_t2(items, outputs)
            raw = [{"id": item["id"], "answer": item["answer"], "output": o} for item, o in zip(items, outputs)]

        stamp = time.strftime("%Y%m%d-%H%M%S")
        raw_path = paths.runs_dir("eval") / f"{name}-{task}-{stamp}.jsonl"
        raw_path.write_text("".join(json.dumps(r) + "\n" for r in raw))
        peak = getattr(model, "peak_vram_mib", lambda: None)()
        row = {
            "time": stamp, "name": name, "task": task,
            "dataset": config["dataset"], "dataset_sha256": sha,
            "decomp_sha256": datasets.registry(config["dataset"])["sha256"]["decomp"] if uses_decomp else None,
            "input_format": input_format, "prompt": prompts.CURRENT[(task, input_format)],
            "model": config["model"], "seed": seed,
            "config": str(config_path), "config_hash": config_hash, "git": _git_commit(),
            "seconds": round(time.time() - started, 1), "peak_vram_mib": peak, "raw": raw_path.name,
            "metrics": metrics,
        }
        RESULTS.parent.mkdir(exist_ok=True)
        with open(RESULTS, "a") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
        if on_row:
            on_row(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="+", type=Path)
    args = ap.parse_args()
    from asmlab.evalkit import report

    try:
        for path in args.config:
            run(path, on_row=lambda row: print(report.one_line(row), flush=True))
    except NotImplementedError:
        raise SystemExit(
            "This run needs code that is still a TODO in modules/m04_eval: metrics.py for\n"
            "every run, and verdict.py for a real model. See modules/m04_eval/BRIEF.md."
        ) from None


if __name__ == "__main__":
    main()
