"""Module 1, step 9: the trained models reach their targets.

These read the result of a real training run, so they are skipped until you
have done one:

    ./lab python -m modules.m01_tiny_transformer.train --preset small
    ./lab python -m modules.m01_tiny_transformer.train --preset medium

The target is on the best validation loss seen during the run. Targets were
set from a reference implementation on this machine's GPU with the same
presets and seed, with slack added. The reference's best validation loss was
0.592 (small, 89 s) and 0.472 (medium, 22 min).
"""

import json
import math

import pytest

from asmlab import paths

TARGETS = {"small": 0.70, "medium": 0.52}


@pytest.mark.parametrize("preset", sorted(TARGETS))
def test_step9_trained_model_reaches_target(preset):
    path = paths.runs_dir(f"m01/{preset}") / "result.json"
    if not path.exists():
        pytest.skip(f"no run yet: ./lab python -m modules.m01_tiny_transformer.train --preset {preset}")
    result = json.loads(path.read_text())
    history = result["history"]
    vocab = result["model_config"]["vocab_size"]
    assert history[0]["step"] == 0
    assert abs(history[0]["val"] - math.log(vocab)) < 0.4, (
        "the loss at step 0 should be close to ln(vocab)"
    )
    best = min(h["val"] for h in history)
    assert best < TARGETS[preset], f"best val loss {best:.3f}"
