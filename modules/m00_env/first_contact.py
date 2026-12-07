"""Module 0 exercise: first contact with tensors and autograd.

Fill in each function. Run the checks with:

    ./lab pytest modules/m00_env/tests/test_first_contact.py

Rules: no torch.nn, no torch.optim, no torch.nn.functional. The point is to
see the pieces those hide. Everything you need is in the two PyTorch
tutorials linked from BRIEF.md.

By the end you will have written a complete training loop for the smallest
possible model: one linear layer. Module 1 keeps this loop and swaps the
model for a transformer.
"""

import torch


def make_batch(device: torch.device) -> torch.Tensor:
    """Return a float32 tensor on `device` with shape (4, 3) holding
    0, 1, ..., 11 in row order (first row is 0, 1, 2)."""
    raise NotImplementedError


def linear_forward(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """A linear layer.

    x: (N, n_in)   a batch of N inputs
    W: (n_out, n_in)
    b: (n_out,)
    returns: (N, n_out)
    """
    raise NotImplementedError


def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error over every element. Returns a 0-dimensional tensor."""
    raise NotImplementedError


def loss_and_grads(
    x: torch.Tensor, W: torch.Tensor, b: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the MSE loss of the linear layer, then use autograd to get its
    gradient with respect to W and b.

    W and b arrive with requires_grad=True and no gradient stored.
    Returns (loss, dloss/dW, dloss/db). Do not derive the gradient by hand;
    the test does that and compares.
    """
    raise NotImplementedError


def sgd_step(params: list[torch.Tensor], lr: float) -> None:
    """One step of gradient descent, in place.

    Each tensor in `params` has a gradient in `.grad`. Update each one with
    p <- p - lr * p.grad, without autograd recording the update, then clear
    the gradient so the next backward() starts from zero.
    """
    raise NotImplementedError


def fit(
    x: torch.Tensor, target: torch.Tensor, steps: int, lr: float
) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """Train a linear layer to map x to target.

    Start W and b at zero, on the same device as x. Run `steps` iterations
    of: forward, loss, backward, sgd_step. Return (W, b, losses) where losses
    has the loss of every step as a Python float.
    """
    raise NotImplementedError
