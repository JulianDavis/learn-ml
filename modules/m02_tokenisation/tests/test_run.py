"""Module 2, step 7: the BPE-token model reaches its target.

Skipped until you have run (needs a finished Module 1):

    ./lab python -m modules.m02_tokenisation.bpe_lm

The reference implementation reached 1.445 per token, which is 0.488 per
character, in 87 s on this machine's GPU. The same model on characters
(Module 1, small preset) reached 0.593 per character.
"""

import json

import pytest

from asmlab import paths

TARGET_PER_CHAR = 0.56


def test_step7_bpe_model_reaches_target():
    path = paths.runs_dir("m02/bpe_lm_512") / "result.json"
    if not path.exists():
        pytest.skip("no run yet: ./lab python -m modules.m02_tokenisation.bpe_lm")
    result = json.loads(path.read_text())
    assert result["best_val_per_char"] < TARGET_PER_CHAR, (
        f"best val loss {result['best_val_per_char']:.3f} per character"
    )
