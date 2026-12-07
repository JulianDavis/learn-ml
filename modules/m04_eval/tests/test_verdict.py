"""Module 4, steps 5 and 6: from logits to a verdict."""

import math

import pytest
import torch

from modules.m01_tiny_transformer.tests.helpers import names_used
from modules.m04_eval import verdict as V

WORDS = ["EQUIVALENT", "DIFFERENT"]
PROMPTS = [
    "The capital of France is",
    "int main(void) {\n    return",
    "ARM assembly:\npush {r4, lr}\nbl helper\npop {r4, pc}\nThe first instruction saves two registers. The last instruction",
    "2 + 2 =",
]


# --------------------------------------------------------------------- step 5

def test_step5_first_token_ids(tok):
    ids = V.first_token_ids(tok, WORDS)
    assert ids == [tok.encode("EQUIVALENT")[0], tok.encode("DIFFERENT")[0]]
    assert all(type(i) is int for i in ids)


def test_step5_first_token_ids_rejects_words_that_start_alike(tok):
    # Both start with the token "DIFF".
    assert tok.encode("DIFFERENT")[0] == tok.encode("DIFFERENCE")[0], "test assumption"
    with pytest.raises(ValueError):
        V.first_token_ids(tok, ["DIFFERENT", "DIFFERENCE"])


def test_step5_verdict_probabilities_by_hand():
    # vocabulary of 5; candidates are tokens 1 and 3
    logits = torch.tensor([[0.0, 2.0, 0.0, 1.0, 0.0],
                           [5.0, 0.0, 0.0, 0.0, 0.0]])
    p, mass = V.verdict_probabilities(logits, [1, 3])
    assert p.shape == (2, 2) and mass.shape == (2,)
    e = math.e
    # row 0: e^2 / (e^2 + e) among the candidates; (e^2 + e) / (e^2 + e + 3) of everything
    assert p[0, 0].item() == pytest.approx(e**2 / (e**2 + e), abs=1e-5)
    assert mass[0].item() == pytest.approx((e**2 + e) / (e**2 + e + 3), abs=1e-5)
    # row 1: the candidates are tied, and nearly all the probability is elsewhere
    assert p[1].tolist() == pytest.approx([0.5, 0.5])
    assert mass[1].item() == pytest.approx(2 / (e**5 + 4), abs=1e-6)


def test_step5_rows_sum_to_one_and_order_follows_ids():
    torch.manual_seed(0)
    logits = torch.randn(6, 50)
    p, mass = V.verdict_probabilities(logits, [7, 3, 20])
    assert torch.allclose(p.sum(dim=1), torch.ones(6), atol=1e-5)
    assert torch.equal(p.argmax(dim=1), logits[:, [7, 3, 20]].argmax(dim=1))
    assert torch.allclose(mass, torch.softmax(logits, dim=1)[:, [7, 3, 20]].sum(dim=1), atol=1e-6)


def test_step5_large_logits_do_not_overflow():
    logits = torch.zeros(1, 10)
    logits[0, 2], logits[0, 5] = 4000.0, 3999.0
    p, mass = V.verdict_probabilities(logits, [2, 5])
    assert torch.isfinite(p).all() and torch.isfinite(mass).all()
    assert p[0, 0].item() == pytest.approx(1 / (1 + math.e**-1), abs=1e-5)
    assert mass[0].item() == pytest.approx(1.0, abs=1e-5)


# --------------------------------------------------------------------- step 6

@pytest.fixture(scope="module")
def singles(model, tok):
    """Reference: each prompt on its own, no padding involved."""
    out = []
    with torch.no_grad():
        for prompt in PROMPTS:
            ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
            out.append(model(ids).logits[0, -1].float().cpu())
    return torch.stack(out)


def test_step6_shape_type_and_place(model, tok):
    logits = V.last_token_logits(model, tok, PROMPTS)
    assert logits.shape == (len(PROMPTS), model.config.vocab_size)
    assert logits.dtype == torch.float32
    assert logits.device.type == "cpu"


def test_step6_batch_matches_one_at_a_time(model, tok, singles):
    logits = V.last_token_logits(model, tok, PROMPTS)
    assert torch.equal(logits.argmax(dim=1), singles.argmax(dim=1)), (
        "the batch predicts different next tokens than the prompts do alone: "
        "is the padding on the left, and is the attention mask passed?"
    )
    assert torch.allclose(logits, singles, atol=5e-3), "close, but not the same numbers as unbatched"


def test_step6_order_and_batch_size_do_not_matter(model, tok, singles):
    assert torch.allclose(V.last_token_logits(model, tok, PROMPTS[::-1]), singles.flip(0), atol=5e-3)
    assert torch.allclose(V.last_token_logits(model, tok, PROMPTS[2:3]), singles[2:3], atol=5e-3)


def test_step6_only_the_last_position_is_computed(model, tok):
    shapes = []
    original = model.forward

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        shapes.append(tuple(out.logits.shape))
        return out

    model.forward = spy
    try:
        V.last_token_logits(model, tok, PROMPTS)
    finally:
        del model.forward
    assert len(shapes) == 1, "one forward pass for the whole batch"
    assert shapes[0] == (len(PROMPTS), 1, model.config.vocab_size), (
        f"the model produced logits of shape {shapes[0]}; ask for the last position only"
    )


def test_step6_works_in_half_precision(tok):
    from modules.m03_inference.common import load_model

    half = load_model(torch.float16)
    logits = V.last_token_logits(half, tok, PROMPTS)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_step6_end_to_end_a_question_with_a_known_answer(model, tok):
    # The leading space matters: after "Answer:" the model writes " Yes", one token.
    ids = V.first_token_ids(tok, [" Yes", " No"])
    prompts = [
        "Question: Is 7 greater than 3? Answer yes or no.\nAnswer:",
        "Question: Is 2 greater than 9? Answer yes or no.\nAnswer:",
    ]
    p, mass = V.verdict_probabilities(V.last_token_logits(model, tok, prompts), ids)
    assert p[0, 0] > p[1, 0], "the model should find Yes more likely for the first question"
    assert (mass > 0.3).all(), "Yes and No should carry much of the probability here"


def test_written_by_hand():
    for fn in (V.first_token_ids, V.verdict_probabilities, V.last_token_logits):
        used = names_used(fn)
        assert "NotImplementedError" not in used, f"{fn.__name__} is not implemented yet"
        assert "generate" not in used, "no text generation here: one forward pass"
