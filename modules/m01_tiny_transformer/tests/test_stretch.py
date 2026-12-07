"""Optional: AdamW by hand. Skipped until stretch_adamw.py is implemented."""

import pytest
import torch

from modules.m01_tiny_transformer.stretch_adamw import AdamW


def test_stretch_adamw_matches_library():
    torch.manual_seed(0)
    x, target = torch.randn(64, 10), torch.randn(64, 3)
    w0, b0 = torch.randn(3, 10), torch.randn(3)

    def run(make_opt):
        w, b = w0.clone().requires_grad_(), b0.clone().requires_grad_()
        opt = make_opt([w, b])
        for _ in range(25):
            opt.zero_grad()
            ((x @ w.T + b - target) ** 2).mean().backward()
            opt.step()
        return w.detach(), b.detach()

    kwargs = dict(lr=1e-2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)
    try:
        got_w, got_b = run(lambda p: AdamW(p, **kwargs))
    except NotImplementedError:
        pytest.skip("stretch exercise not attempted")
    want_w, want_b = run(lambda p: torch.optim.AdamW(p, **kwargs))
    assert torch.allclose(got_w, want_w, atol=1e-5)
    assert torch.allclose(got_b, want_b, atol=1e-5)
