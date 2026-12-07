"""Module 1, steps 1 to 6: the model. Run one step at a time:

    ./lab pytest modules/m01_tiny_transformer -k step1

These run on the CPU with small tensors, so they are fast and deterministic.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from modules.m01_tiny_transformer import model as m
from modules.m01_tiny_transformer.tests.helpers import assert_written_by_hand

CFG = m.Config(vocab_size=23, block_size=16, n_layer=2, n_head=4, d_model=32)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def randomise(module):
    """Give every parameter a non-trivial value, so mistakes cannot hide
    behind zero biases or unit scales."""
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn_like(p) * 0.5)
    return module


# ---- step 1: cross_entropy ------------------------------------------------

def test_step1_cross_entropy_matches_library():
    logits = torch.randn(4, 7, 11)
    targets = torch.randint(0, 11, (4, 7))
    want = F.cross_entropy(logits.view(-1, 11), targets.view(-1))
    assert m.cross_entropy(logits, targets).item() == pytest.approx(want.item(), rel=1e-5)
    # also with a single leading dimension
    assert m.cross_entropy(logits[0], targets[0]).item() == pytest.approx(
        F.cross_entropy(logits[0], targets[0]).item(), rel=1e-5
    )


def test_step1_cross_entropy_returns_a_scalar():
    loss = m.cross_entropy(torch.randn(2, 3, 5), torch.randint(0, 5, (2, 3)))
    assert loss.dim() == 0


def test_step1_uniform_guess_costs_ln_v():
    loss = m.cross_entropy(torch.zeros(6, 50), torch.randint(0, 50, (6,)))
    assert loss.item() == pytest.approx(math.log(50), rel=1e-5)


def test_step1_cross_entropy_is_stable_for_large_scores():
    logits = torch.tensor([[1000.0, 0.0], [1000.0, 0.0]])
    loss = m.cross_entropy(logits, torch.tensor([0, 1]))
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(500.0)  # (0 + 1000) / 2


def test_step1_gradient_is_softmax_minus_one_hot():
    logits = torch.randn(5, 9, requires_grad=True)
    targets = torch.randint(0, 9, (5,))
    m.cross_entropy(logits, targets).backward()
    want = (torch.softmax(logits.detach(), dim=-1) - F.one_hot(targets, 9)) / 5
    assert torch.allclose(logits.grad, want, atol=1e-6)


def test_step1_written_by_hand():
    assert_written_by_hand(
        m.cross_entropy, "cross_entropy", "log_softmax", "nll_loss", "CrossEntropyLoss", "NLLLoss"
    )


# ---- step 2: LayerNorm ----------------------------------------------------

def test_step2_layernorm_matches_library():
    ln = randomise(m.LayerNorm(16))
    x = torch.randn(3, 5, 16) * 4 + 2
    want = F.layer_norm(x, (16,), ln.weight, ln.bias, ln.eps)
    assert torch.allclose(ln(x), want, atol=1e-5)


def test_step2_layernorm_normalises_each_position():
    y = m.LayerNorm(64)(torch.randn(2, 7, 64) * 10 + 3)
    assert torch.allclose(y.mean(dim=-1), torch.zeros(2, 7), atol=1e-4)
    assert torch.allclose(y.var(dim=-1, unbiased=False), torch.ones(2, 7), atol=1e-3)


def test_step2_written_by_hand():
    assert_written_by_hand(m.LayerNorm.forward, "layer_norm", "LayerNorm", "normalize")


# ---- step 3: CausalSelfAttention ------------------------------------------

def reference_attention(attn, x):
    B, T, C = x.shape
    q, k, v = attn.qkv(x).split(C, dim=2)
    heads = lambda t: t.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)  # noqa: E731
    y = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=True)
    return attn.proj(y.transpose(1, 2).contiguous().view(B, T, C))


def test_step3_attention_shape():
    attn = m.CausalSelfAttention(CFG)
    assert attn(torch.randn(3, 10, CFG.d_model)).shape == (3, 10, CFG.d_model)


def test_step3_attention_matches_reference():
    attn = randomise(m.CausalSelfAttention(CFG))
    for T in (1, 5, CFG.block_size):
        x = torch.randn(2, T, CFG.d_model)
        assert torch.allclose(attn(x), reference_attention(attn, x), atol=1e-4), f"T={T}"


def test_step3_attention_cannot_see_the_future():
    attn = randomise(m.CausalSelfAttention(CFG))
    x = torch.randn(2, 12, CFG.d_model)
    changed = x.clone()
    changed[:, 7:] = torch.randn(2, 5, CFG.d_model)
    a, b = attn(x), attn(changed)
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-5), "positions before 7 saw a later token"
    assert not torch.allclose(a[:, 7:], b[:, 7:], atol=1e-5)


def test_step3_first_position_attends_only_to_itself():
    attn = randomise(m.CausalSelfAttention(CFG))
    x = torch.randn(2, 6, CFG.d_model)
    v0 = attn.qkv(x)[:, 0, 2 * CFG.d_model :]  # the value chunk at position 0
    assert torch.allclose(attn(x)[:, 0], attn.proj(v0), atol=1e-5)


def test_step3_written_by_hand():
    assert_written_by_hand(
        m.CausalSelfAttention.forward, "scaled_dot_product_attention", "MultiheadAttention"
    )


# ---- step 4: MLP and Block ------------------------------------------------

def test_step4_mlp():
    mlp = randomise(m.MLP(CFG))
    x = torch.randn(2, 5, CFG.d_model)
    assert torch.allclose(mlp(x), mlp.proj(F.gelu(mlp.fc(x))), atol=1e-5)


def silence(layer):
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)


def test_step4_block_is_identity_when_both_sublayers_are_silent():
    block = randomise(m.Block(CFG))
    silence(block.attn.proj)
    silence(block.mlp.proj)
    x = torch.randn(2, 8, CFG.d_model)
    assert torch.allclose(block(x), x), "the residual path must carry x through unchanged"


def test_step4_block_adds_attention_of_normalised_input():
    block = randomise(m.Block(CFG))
    silence(block.mlp.proj)
    x = torch.randn(2, 8, CFG.d_model)
    assert torch.allclose(block(x) - x, block.attn(block.ln1(x)), atol=1e-4)


def test_step4_block_adds_mlp_of_normalised_input():
    block = randomise(m.Block(CFG))
    silence(block.attn.proj)
    x = torch.randn(2, 8, CFG.d_model)
    assert torch.allclose(block(x) - x, block.mlp(block.ln2(x)), atol=1e-4)


def test_step4_mlp_reads_the_output_of_the_attention_sublayer():
    block = randomise(m.Block(CFG))
    x = torch.randn(2, 8, CFG.d_model)
    mid = x + block.attn(block.ln1(x))
    assert torch.allclose(block(x), mid + block.mlp(block.ln2(mid)), atol=1e-4)


# ---- step 5: GPT ----------------------------------------------------------

def test_step5_logits_shape_and_no_loss_without_targets():
    gpt = m.GPT(CFG)
    logits, loss = gpt(torch.randint(0, CFG.vocab_size, (3, 10)))
    assert logits.shape == (3, 10, CFG.vocab_size)
    assert loss is None


def test_step5_loss_is_cross_entropy_of_the_logits():
    gpt = m.GPT(CFG)
    idx = torch.randint(0, CFG.vocab_size, (3, 10))
    targets = torch.randint(0, CFG.vocab_size, (3, 10))
    logits, loss = gpt(idx, targets)
    want = F.cross_entropy(logits.view(-1, CFG.vocab_size), targets.view(-1))
    assert loss.item() == pytest.approx(want.item(), rel=1e-5)


def test_step5_untrained_model_scores_like_a_uniform_guess():
    gpt = m.GPT(CFG)
    idx = torch.randint(0, CFG.vocab_size, (8, CFG.block_size))
    targets = torch.randint(0, CFG.vocab_size, (8, CFG.block_size))
    _, loss = gpt(idx, targets)
    assert abs(loss.item() - math.log(CFG.vocab_size)) < 0.15


def test_step5_model_cannot_see_the_future():
    gpt = randomise(m.GPT(CFG))
    idx = torch.randint(0, CFG.vocab_size, (2, 12))
    changed = idx.clone()
    changed[:, 7:] = (changed[:, 7:] + 1) % CFG.vocab_size
    a, _ = gpt(idx)
    b, _ = gpt(changed)
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-4)


def test_step5_position_matters():
    gpt = randomise(m.GPT(CFG))
    logits, _ = gpt(torch.full((1, 8), 3))
    assert not torch.allclose(logits[0, 0], logits[0, 5], atol=1e-3), (
        "the same token at two positions gave the same output: is the position embedding added?"
    )


def test_step5_rejects_sequences_longer_than_block_size():
    gpt = m.GPT(CFG)
    with pytest.raises(AssertionError):
        gpt(torch.zeros(1, CFG.block_size + 1, dtype=torch.long))


def test_step5_every_parameter_gets_a_gradient():
    gpt = m.GPT(CFG)
    idx = torch.randint(0, CFG.vocab_size, (2, 8))
    _, loss = gpt(idx, idx)
    loss.backward()
    missing = [n for n, p in gpt.named_parameters() if p.grad is None]
    assert not missing, f"no gradient reached: {missing}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_step5_runs_on_the_gpu():
    gpt = m.GPT(CFG).cuda()
    logits, _ = gpt(torch.randint(0, CFG.vocab_size, (2, 8), device="cuda"))
    assert logits.device.type == "cuda"


# ---- step 6: generate -----------------------------------------------------

def greedy_reference(gpt, idx, n):
    for _ in range(n):
        logits, _ = gpt(idx[:, -gpt.cfg.block_size :])
        idx = torch.cat([idx, logits[:, -1].argmax(dim=-1, keepdim=True)], dim=1)
    return idx


def test_step6_generate_extends_the_prompt():
    gpt = randomise(m.GPT(CFG)).eval()
    idx = torch.randint(0, CFG.vocab_size, (3, 4))
    out = gpt.generate(idx, 6)
    assert out.shape == (3, 10)
    assert out.dtype == torch.long
    assert torch.equal(out[:, :4], idx)
    assert not out.requires_grad


def test_step6_temperature_zero_is_greedy():
    gpt = randomise(m.GPT(CFG)).eval()
    idx = torch.randint(0, CFG.vocab_size, (2, 3))
    with torch.no_grad():
        want = greedy_reference(gpt, idx, 8)
    assert torch.equal(gpt.generate(idx, 8, temperature=0.0), want)


def test_step6_top_k_one_is_greedy():
    gpt = randomise(m.GPT(CFG)).eval()
    idx = torch.randint(0, CFG.vocab_size, (2, 3))
    with torch.no_grad():
        want = greedy_reference(gpt, idx, 8)
    assert torch.equal(gpt.generate(idx, 8, temperature=1.0, top_k=1), want)


def test_step6_top_k_limits_the_choices():
    gpt = randomise(m.GPT(CFG)).eval()
    idx = torch.randint(0, CFG.vocab_size, (1, 5)).repeat(200, 1)
    with torch.no_grad():
        logits, _ = gpt(idx[:1])
    allowed = set(logits[0, -1].topk(3).indices.tolist())
    drawn = set(gpt.generate(idx, 1, temperature=1.0, top_k=3)[:, -1].tolist())
    assert drawn <= allowed
    assert len(drawn) > 1, "sampling should not always pick the same token"


def test_step6_context_longer_than_block_size_is_cropped():
    gpt = randomise(m.GPT(CFG)).eval()
    idx = torch.randint(0, CFG.vocab_size, (1, CFG.block_size + 5))
    out = gpt.generate(idx, 3, temperature=0.0)
    assert out.shape == (1, CFG.block_size + 8)


def test_step6_sampling_is_reproducible_with_a_seed():
    gpt = randomise(m.GPT(CFG)).eval()
    idx = torch.randint(0, CFG.vocab_size, (2, 3))
    torch.manual_seed(123)
    a = gpt.generate(idx, 10)
    torch.manual_seed(123)
    b = gpt.generate(idx, 10)
    assert torch.equal(a, b)


def test_step6_generate_leaves_the_mode_alone():
    gpt = m.GPT(CFG).train()
    gpt.generate(torch.zeros(1, 1, dtype=torch.long), 2)
    assert gpt.training
