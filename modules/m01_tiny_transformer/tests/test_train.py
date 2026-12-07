"""Module 1, steps 7 and 8: the training loop.

    ./lab pytest modules/m01_tiny_transformer -k step7
"""

import math

import pytest
import torch

from modules.m01_tiny_transformer import model as m
from modules.m01_tiny_transformer import train as t

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TINY = m.Config(vocab_size=20, block_size=32, n_layer=2, n_head=2, d_model=64)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# ---- step 7: get_batch ----------------------------------------------------

def test_step7_get_batch_shapes_and_device():
    x, y = t.get_batch(torch.arange(1000), 16, 8, DEVICE)
    assert x.shape == y.shape == (8, 16)
    assert x.dtype == y.dtype == torch.long
    assert x.device.type == y.device.type == DEVICE.type


def test_step7_get_batch_rows_are_consecutive_and_y_is_x_shifted():
    # With data = 0, 1, 2, ... a window starting at s is s, s+1, s+2, ...
    x, y = t.get_batch(torch.arange(1000), 16, 8, torch.device("cpu"))
    assert torch.all(x[:, 1:] - x[:, :-1] == 1), "each row must be consecutive tokens"
    assert torch.equal(y, x + 1), "y must be x shifted one token to the right"


def test_step7_get_batch_starts_are_random():
    x, _ = t.get_batch(torch.arange(100_000), 16, 64, torch.device("cpu"))
    assert len(set(x[:, 0].tolist())) > 32


def test_step7_get_batch_uses_every_valid_start_and_never_runs_off_the_end():
    # 19 tokens, windows of 16: valid starts are 0, 1 and 2.
    data = torch.arange(19)
    starts = set()
    for _ in range(100):
        x, y = t.get_batch(data, 16, 4, torch.device("cpu"))
        assert y.max().item() <= 18
        starts |= set(x[:, 0].tolist())
    assert starts == {0, 1, 2}


# ---- step 7: lr_at --------------------------------------------------------

def test_step7_lr_schedule():
    tc = t.TrainConfig(max_steps=1000, warmup_steps=100, max_lr=1e-3, min_lr=1e-4)
    assert t.lr_at(0, tc) == pytest.approx(1e-5)
    assert t.lr_at(49, tc) == pytest.approx(5e-4)
    assert t.lr_at(99, tc) == pytest.approx(1e-3)
    assert t.lr_at(100, tc) == pytest.approx(1e-3)
    assert t.lr_at(550, tc) == pytest.approx(5.5e-4)  # halfway down the cosine
    assert t.lr_at(1000, tc) == pytest.approx(1e-4)
    assert t.lr_at(5000, tc) == pytest.approx(1e-4)
    decay = [t.lr_at(s, tc) for s in range(100, 1001)]
    assert all(a >= b for a, b in zip(decay, decay[1:])), "must only go down after warmup"


# ---- step 7: train_step ---------------------------------------------------

def test_step7_train_step_returns_a_float_and_changes_the_weights():
    model = m.GPT(TINY).to(DEVICE)
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, TINY.vocab_size, (4, 32), device=DEVICE)
    y = torch.randint(0, TINY.vocab_size, (4, 32), device=DEVICE)
    loss = t.train_step(model, opt, x, y, grad_clip=1.0)
    assert isinstance(loss, float)
    assert loss == pytest.approx(math.log(TINY.vocab_size), abs=0.2)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_step7_train_step_clips_the_gradient():
    # Plain SGD with lr 1 moves the weights by exactly the (clipped) gradient.
    model = m.GPT(TINY).to(DEVICE)
    before = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    x = torch.randint(0, TINY.vocab_size, (4, 32), device=DEVICE)
    t.train_step(model, opt, x, x, grad_clip=1e-3)
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    moved = (after - before).norm().item()
    assert 0.9e-3 < moved < 1.01e-3, f"weights moved by {moved:.2e}; expected the clip value 1e-3"


def test_step7_train_step_does_not_accumulate_gradients():
    # Two models, same start. One takes the same step twice in a row from
    # scratch each time; gradients left over from step 1 would change step 2.
    x = torch.randint(0, TINY.vocab_size, (4, 32), device=DEVICE)
    torch.manual_seed(1)
    a = m.GPT(TINY).to(DEVICE)
    torch.manual_seed(1)
    b = m.GPT(TINY).to(DEVICE)
    opt_a = torch.optim.SGD(a.parameters(), lr=0.1)
    opt_b = torch.optim.SGD(b.parameters(), lr=0.1)
    t.train_step(a, opt_a, x, x, grad_clip=1e9)
    t.train_step(a, opt_a, x, x, grad_clip=1e9)
    for _ in range(2):  # reference: explicit zero_grad every time
        opt_b.zero_grad(set_to_none=True)
        _, loss = b(x, x)
        loss.backward()
        opt_b.step()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-5)


def test_step7_can_memorise_one_batch():
    """The classic sanity check: a correct model and training step can drive
    the loss on a single small batch to almost zero."""
    model = m.GPT(TINY).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, TINY.vocab_size, (8, 32), device=DEVICE)
    y = torch.randint(0, TINY.vocab_size, (8, 32), device=DEVICE)
    for _ in range(400):
        loss = t.train_step(model, opt, x, y, grad_clip=1.0)
    assert loss < 0.1, f"loss after 400 steps on one batch is {loss:.3f}"


# ---- step 8: estimate_loss and fit ----------------------------------------

def test_step8_estimate_loss():
    model = m.GPT(TINY).to(DEVICE).train()
    data = torch.randint(0, TINY.vocab_size, (5000,))
    loss = t.estimate_loss(model, data, batch_size=16, n_batches=5, device=DEVICE)
    assert isinstance(loss, float)
    assert loss == pytest.approx(math.log(TINY.vocab_size), abs=0.2)
    assert model.training, "must restore train mode"
    assert all(p.grad is None for p in model.parameters()), "must not compute gradients"
    model.eval()
    t.estimate_loss(model, data, batch_size=16, n_batches=2, device=DEVICE)
    assert not model.training, "must restore eval mode too"


def test_step8_fit_learns_a_repeating_pattern():
    # A sequence with period 7. Once the model has seen a few tokens it can
    # predict every next one, so the loss should fall close to zero.
    pattern = torch.tensor([3, 1, 4, 1, 5, 9, 2])
    data = pattern.repeat(1000)
    model = m.GPT(TINY).to(DEVICE)
    tc = t.TrainConfig(
        max_steps=300, batch_size=32, max_lr=3e-3, min_lr=3e-4,
        warmup_steps=20, eval_every=100, eval_batches=5,
    )
    lines = []
    history = t.fit(model, data, data, tc, DEVICE, log=lines.append)

    assert [h["step"] for h in history] == [0, 100, 200, 299]
    assert len(lines) == len(history), "call log() once per evaluation"
    for h in history:
        assert set(h) >= {"step", "train", "val", "lr"}
        assert h["lr"] == pytest.approx(t.lr_at(h["step"], tc))
    assert history[0]["val"] > 1.5
    assert history[-1]["val"] < 0.3, f"final val loss {history[-1]['val']:.3f}"
