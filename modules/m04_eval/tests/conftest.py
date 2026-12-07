"""Shared fixtures: the Module 3 model, loaded once for the whole test run."""

import pytest
import torch

from modules.m03_inference.common import load_model, load_tokenizer


@pytest.fixture(scope="session")
def tok():
    return load_tokenizer()


@pytest.fixture(scope="session")
def model():
    return load_model(torch.float32)
