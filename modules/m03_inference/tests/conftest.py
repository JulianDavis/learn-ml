"""The model is loaded once for all Module 3 tests (about 1 GB of VRAM)."""

import pytest

from modules.m03_inference import common


@pytest.fixture(scope="session")
def tok():
    return common.load_tokenizer()


@pytest.fixture(scope="session")
def model():
    return common.load_model()


@pytest.fixture(scope="session")
def prompt_ids(tok, model):
    text = "int add(int a, int b) {\n    return"
    return tok(text, return_tensors="pt").input_ids[0].to(model.device)
