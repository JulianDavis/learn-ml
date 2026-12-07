"""Module 1 stretch (optional): the AdamW optimizer by hand.

Its test is skipped until you implement it:

    ./lab pytest modules/m01_tiny_transformer -k stretch
"""

from __future__ import annotations

import torch


class AdamW:
    """Adam with decoupled weight decay, matching torch.optim.AdamW.

    For each parameter p with gradient g, on update number t (starting at 1):

        p <- p - lr * weight_decay * p            (decay, applied to the weight directly)
        m <- beta1 * m + (1 - beta1) * g          (running mean of the gradient)
        v <- beta2 * v + (1 - beta2) * g * g      (running mean of its square)
        m_hat = m / (1 - beta1 ** t)              (correct the bias from starting at zero)
        v_hat = v / (1 - beta2 ** t)
        p <- p - lr * m_hat / (sqrt(v_hat) + eps)

    m and v start at zero, one of each per parameter.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        # TODO: per-parameter state (m, v) and the update counter

    def zero_grad(self) -> None:
        raise NotImplementedError  # TODO stretch

    @torch.no_grad()
    def step(self) -> None:
        raise NotImplementedError  # TODO stretch
