"""Module 3, steps 1 to 5.

    ./lab pytest modules/m03_inference -k step1

The first test in a run takes a few seconds while the model loads.
"""

import math

import pytest
import torch

from modules.m01_tiny_transformer.tests.helpers import assert_written_by_hand, attributes_used
from modules.m03_inference import inference as inf

PROMPTS = [
    "int add(int a, int b) {\n    return",
    "#include <stdint.h>\n\nuint32_t rotl(uint32_t x, int n) {\n",
    "push {r4, lr}\nmov r4, r0\nbl",
]


def encode(tok, model, text):
    return tok(text, return_tensors="pt").input_ids[0].to(model.device)


def library_greedy(model, tok, ids, n):
    # The model ships with default generation settings (sampling, and a
    # repetition penalty of 1.05 that changes even greedy output). Turn them
    # all off to get plain greedy decoding.
    out = model.generate(
        ids[None], attention_mask=torch.ones_like(ids[None]), max_new_tokens=n,
        do_sample=False, temperature=None, top_p=None, top_k=None,
        repetition_penalty=1.0,
        pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
    )
    return out[0]


# ---- step 1 ---------------------------------------------------------------

def test_step1_next_token_logits(model, prompt_ids):
    logits = inf.next_token_logits(model, prompt_ids)
    assert logits.shape == (model.config.vocab_size,)
    assert logits.dtype == torch.float32
    assert not logits.requires_grad
    with torch.no_grad():
        want = model(prompt_ids[None]).logits[0, -1].float()
    assert torch.allclose(logits, want, atol=1e-4)


def test_step1_softmax_matches_library():
    z = torch.randn(4, 50) * 3
    assert torch.allclose(inf.softmax(z), torch.softmax(z, dim=-1), atol=1e-6)
    assert torch.allclose(inf.softmax(z, 0.5), torch.softmax(z / 0.5, dim=-1), atol=1e-6)
    assert torch.allclose(inf.softmax(z).sum(dim=-1), torch.ones(4), atol=1e-5)


def test_step1_softmax_is_stable_and_handles_minus_infinity():
    p = inf.softmax(torch.tensor([1000.0, 999.0, float("-inf")]))
    assert torch.isfinite(p).all()
    assert p[2].item() == 0.0
    assert p[0].item() == pytest.approx(1 / (1 + math.exp(-1)), rel=1e-5)


def test_step1_written_by_hand():
    assert_written_by_hand(inf.softmax, "softmax", "log_softmax")


# ---- step 2 ---------------------------------------------------------------

@pytest.mark.parametrize("prompt", PROMPTS)
def test_step2_greedy_matches_the_library(model, tok, prompt):
    ids = encode(tok, model, prompt)
    want = library_greedy(model, tok, ids, 24)
    got = inf.greedy(model, ids, 24, eos_id=tok.eos_token_id)
    assert got.tolist() == want.tolist(), (
        f"\nyours:   {tok.decode(got)!r}\nlibrary: {tok.decode(want)!r}"
    )


def test_step2_greedy_returns_the_prompt_plus_new_tokens(model, prompt_ids):
    out = inf.greedy(model, prompt_ids, 5)
    assert out.dim() == 1 and len(out) == len(prompt_ids) + 5
    assert torch.equal(out[: len(prompt_ids)], prompt_ids)


def test_step2_greedy_stops_at_eos(model, prompt_ids):
    first = inf.greedy(model, prompt_ids, 1)[-1].item()
    out = inf.greedy(model, prompt_ids, 10, eos_id=first)  # pretend that token ends the text
    assert len(out) == len(prompt_ids) + 1 and out[-1].item() == first


def test_step2_written_by_hand():
    assert_written_by_hand(inf.greedy, "generate")


# ---- step 3 ---------------------------------------------------------------

def from_probs(probs):
    return torch.log(torch.tensor(probs))


def kept(filtered):
    return torch.isfinite(filtered).nonzero().flatten().tolist()


def test_step3_top_k_filter():
    z = torch.tensor([1.0, 5.0, 3.0, 4.0, 2.0])
    out = inf.top_k_filter(z, 2)
    assert kept(out) == [1, 3]
    assert out[1] == 5.0 and out[3] == 4.0
    assert out[0] == float("-inf")
    assert torch.equal(inf.top_k_filter(z, 99), z)
    assert z[0] == 1.0, "must not modify its input"


def test_step3_top_p_filter_worked_example():
    z = from_probs([0.5, 0.3, 0.15, 0.05])
    assert kept(inf.top_p_filter(z, 0.45)) == [0]
    assert kept(inf.top_p_filter(z, 0.6)) == [0, 1]
    assert kept(inf.top_p_filter(z, 0.9)) == [0, 1, 2]
    assert kept(inf.top_p_filter(z, 0.99)) == [0, 1, 2, 3]


def test_step3_top_p_filter_works_in_any_order_and_keeps_scores():
    z = from_probs([0.05, 0.5, 0.15, 0.3])
    out = inf.top_p_filter(z, 0.6)
    assert kept(out) == [1, 3]
    assert out[1] == z[1] and out[3] == z[3]
    assert torch.isfinite(z).all(), "must not modify its input"


def test_step3_top_p_filter_always_keeps_the_best_token():
    z = from_probs([0.4, 0.35, 0.25])
    assert kept(inf.top_p_filter(z, 0.01)) == [0]


def test_step3_top_p_filter_keeps_the_smallest_sufficient_set():
    torch.manual_seed(0)
    for _ in range(20):
        z = torch.randn(200) * 2
        p = float(torch.empty(1).uniform_(0.1, 0.95))
        probs = torch.softmax(z, dim=-1)
        chosen = kept(inf.top_p_filter(z, p))
        total = probs[chosen].sum().item()
        assert total >= p - 1e-5
        assert total - probs[chosen].min().item() < p, "one token too many was kept"
        assert probs[chosen].min() >= probs[[i for i in range(200) if i not in chosen]].max()


def test_step3_sample_token_temperature_zero_and_top_k_one_are_greedy():
    z = torch.tensor([0.1, 2.0, 1.9, -3.0])
    assert inf.sample_token(z, temperature=0) == 1
    assert all(inf.sample_token(z, top_k=1) == 1 for _ in range(20))
    assert isinstance(inf.sample_token(z), int)


def test_step3_sample_token_follows_the_distribution():
    z = from_probs([0.6, 0.3, 0.1])
    g = torch.Generator().manual_seed(0)
    draws = [inf.sample_token(z, generator=g) for _ in range(4000)]
    freq = [draws.count(i) / len(draws) for i in range(3)]
    assert freq == pytest.approx([0.6, 0.3, 0.1], abs=0.03)


def test_step3_sample_token_temperature_sharpens_and_flattens():
    z = from_probs([0.6, 0.3, 0.1])
    g = torch.Generator().manual_seed(0)
    cold = [inf.sample_token(z, temperature=0.25, generator=g) for _ in range(2000)]
    hot = [inf.sample_token(z, temperature=4.0, generator=g) for _ in range(2000)]
    assert cold.count(0) / 2000 > 0.9
    assert hot.count(2) / 2000 > 0.2


def test_step3_sample_token_applies_the_filters():
    z = from_probs([0.5, 0.3, 0.15, 0.05])
    g = torch.Generator().manual_seed(0)
    assert {inf.sample_token(z, top_k=2, generator=g) for _ in range(300)} == {0, 1}
    assert {inf.sample_token(z, top_p=0.9, generator=g) for _ in range(300)} == {0, 1, 2}


def test_step3_sample_token_is_reproducible():
    z = torch.randn(1000)
    a = [inf.sample_token(z, generator=torch.Generator().manual_seed(7)) for _ in range(3)]
    b = [inf.sample_token(z, generator=torch.Generator().manual_seed(7)) for _ in range(3)]
    assert a == b


def test_step3_written_by_hand():
    for fn in (inf.top_k_filter, inf.top_p_filter, inf.sample_token):
        assert_written_by_hand(fn, "TopPLogitsWarper", "TopKLogitsWarper", "generate")
        # Calling your own softmax() is the point; torch.softmax / F.softmax is not.
        assert "softmax" not in attributes_used(fn), "use your own softmax()"


# ---- step 4 ---------------------------------------------------------------

@pytest.mark.parametrize("prompt", PROMPTS)
def test_step4_cached_matches_uncached(model, tok, prompt):
    ids = encode(tok, model, prompt)
    want = library_greedy(model, tok, ids, 24)
    got = inf.greedy_cached(model, ids, 24, eos_id=tok.eos_token_id)
    assert got.tolist() == want.tolist()


def test_step4_cached_feeds_one_token_at_a_time(model, prompt_ids, monkeypatch):
    lengths = []
    original = model.forward

    def spy(*args, **kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        lengths.append(input_ids.shape[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "forward", spy)
    inf.greedy_cached(model, prompt_ids, 6)
    assert lengths[0] == len(prompt_ids), "first call: the whole prompt"
    assert lengths[1:] == [1] * (len(lengths) - 1), "later calls: one new token each"
    assert 6 <= len(lengths) <= 7


def test_step4_cached_stops_at_eos(model, prompt_ids):
    first = inf.greedy_cached(model, prompt_ids, 1)[-1].item()
    out = inf.greedy_cached(model, prompt_ids, 10, eos_id=first)
    assert len(out) == len(prompt_ids) + 1


def test_step4_written_by_hand():
    assert_written_by_hand(inf.greedy_cached, "generate")


# ---- step 5 ---------------------------------------------------------------

def test_step5_answer_probabilities_are_a_softmax_over_the_candidates(model, tok):
    prompt = "int add(int a, int b) {\n    return a"
    answers = [" +", " -", " *"]
    got = inf.answer_probabilities(model, tok, prompt, answers)
    assert list(got) == answers
    assert all(isinstance(v, float) for v in got.values())
    assert sum(got.values()) == pytest.approx(1.0, abs=1e-5)

    ids = encode(tok, model, prompt)
    with torch.no_grad():
        logits = model(ids[None]).logits[0, -1].float()
    firsts = [tok.encode(a)[0] for a in answers]
    want = torch.softmax(logits[firsts], dim=-1).tolist()
    assert list(got.values()) == pytest.approx(want, abs=1e-4)


def test_step5_the_model_knows_what_add_does(model, tok):
    got = inf.answer_probabilities(
        model, tok, "int add(int a, int b) {\n    return a", [" +", " -"]
    )
    assert got[" +"] > 0.9


def test_step5_candidates_must_start_with_different_tokens(model, tok):
    with pytest.raises(AssertionError):
        inf.answer_probabilities(model, tok, "x =", [" 1", " 1 + 1"])
