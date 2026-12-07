"""Checks for the Module 0 exercise. These fail until first_contact.py is filled in."""

import pytest
import torch

from modules.m00_env import first_contact as fc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def problem():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(256, 3, generator=g).to(DEVICE)
    true_W = torch.tensor([[1.5, -2.0, 0.5], [0.0, 3.0, -1.0]], device=DEVICE)
    true_b = torch.tensor([0.25, -0.75], device=DEVICE)
    target = x @ true_W.T + true_b
    return x, true_W, true_b, target


def test_make_batch():
    t = fc.make_batch(DEVICE)
    assert t.shape == (4, 3)
    assert t.dtype == torch.float32
    assert t.device.type == DEVICE.type
    assert t[0].tolist() == [0.0, 1.0, 2.0]
    assert t[3, 2].item() == 11.0


def test_linear_forward(problem):
    x, W, b, target = problem
    out = fc.linear_forward(x, W, b)
    assert out.shape == (256, 2)
    assert torch.allclose(out, target, atol=1e-5)


def test_mse():
    pred = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=DEVICE)
    target = torch.tensor([[1.0, 0.0], [0.0, 4.0]], device=DEVICE)
    loss = fc.mse(pred, target)
    assert loss.dim() == 0
    assert loss.item() == pytest.approx((0 + 4 + 9 + 0) / 4)


def test_loss_and_grads_match_hand_derivation(problem):
    x, _, _, target = problem
    g = torch.Generator().manual_seed(1)
    W = torch.randn(2, 3, generator=g).to(DEVICE).requires_grad_()
    b = torch.randn(2, generator=g).to(DEVICE).requires_grad_()
    loss, dW, db = fc.loss_and_grads(x, W, b, target)

    with torch.no_grad():
        err = x @ W.T + b - target  # (N, n_out)
        scale = 2.0 / err.numel()
        want_dW = scale * err.T @ x
        want_db = scale * err.sum(dim=0)
        want_loss = err.pow(2).mean()
    assert loss.item() == pytest.approx(want_loss.item(), rel=1e-5)
    assert torch.allclose(dW, want_dW, atol=1e-5)
    assert torch.allclose(db, want_db, atol=1e-5)


def test_sgd_step():
    p = torch.tensor([1.0, 2.0], device=DEVICE, requires_grad=True)
    (p * torch.tensor([3.0, -1.0], device=DEVICE)).sum().backward()
    fc.sgd_step([p], lr=0.5)
    assert p.tolist() == [1.0 - 0.5 * 3.0, 2.0 + 0.5 * 1.0]
    assert p.requires_grad and p.is_leaf, "the update must not be recorded by autograd"
    assert p.grad is None or torch.all(p.grad == 0), "gradient must be cleared"


def test_fit_recovers_the_true_weights(problem):
    x, true_W, true_b, target = problem
    W, b, losses = fc.fit(x, target, steps=500, lr=0.1)
    assert len(losses) == 500 and all(isinstance(v, float) for v in losses)
    assert losses[-1] < losses[0]
    assert losses[-1] < 1e-6
    assert torch.allclose(W, true_W, atol=1e-2)
    assert torch.allclose(b, true_b, atol=1e-2)
