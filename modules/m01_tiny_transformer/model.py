"""Module 1: a decoder-only transformer, written by hand.

Fill in every function marked TODO, in the order of the steps. Each step has
tests:

    ./lab pytest modules/m01_tiny_transformer -k step1

Rules. You may use: tensor operations, nn.Module, nn.Parameter, nn.Linear,
nn.Embedding, torch.softmax, torch.logsumexp, F.gelu. You may not use the
library versions of the things you are building: F.cross_entropy,
F.log_softmax, F.layer_norm, nn.LayerNorm, F.scaled_dot_product_attention,
nn.MultiheadAttention, nn.TransformerDecoderLayer. The tests check.

The layers (the parameters) are already declared for you in each __init__,
so the tests can compare your arithmetic against a reference using the same
weights. Your job is the forward pass: what happens to the numbers.

Shapes used throughout:
    B  batch size
    T  sequence length (number of tokens), at most cfg.block_size
    C  width of the model, cfg.d_model
    V  vocabulary size
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: F401  (F.gelu is allowed)


@dataclass
class Config:
    vocab_size: int
    block_size: int = 256  # longest sequence the model can see
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128


# --------------------------------------------------------------------------
# Step 1. The loss.
# --------------------------------------------------------------------------

def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy between predictions and the correct tokens.

    logits:  (..., V) raw scores, any number of leading dimensions
    targets: (...)    int64 token ids, same leading dimensions
    returns: 0-dimensional tensor

    For one position, with scores z and correct token t:
        loss = -log( exp(z[t]) / sum_j exp(z[j]) )  =  logsumexp(z) - z[t]
    Average that over every position.

    It must stay finite when scores are large (try z = [1000, 0]): never
    compute exp() of a raw score yourself. torch.logsumexp handles it.
    """
    raise NotImplementedError  # TODO step 1


# --------------------------------------------------------------------------
# Step 2. Layer normalisation.
# --------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """Normalise each position's vector to zero mean and unit variance,
    then apply a learned per-feature scale and shift."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., C) -> (..., C)

        Over the last dimension only:
            y = (x - mean) / sqrt(variance + eps) * weight + bias
        Variance is the plain mean of squared deviations (divide by C).
        """
        raise NotImplementedError  # TODO step 2


# --------------------------------------------------------------------------
# Step 3. Causal self-attention. The heart of the model.
# --------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        # One linear layer produces queries, keys and values together.
        # Its output splits along the last dimension into three chunks of
        # width C, in the order: query, key, value.
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> (B, T, C)

        1. q, k, v = the three C-wide chunks of self.qkv(x).
        2. Split each into heads: (B, T, C) -> (B, n_head, T, C / n_head).
           Each head is an independent, narrower attention.
        3. Scores: for every pair of positions (i, j), the dot product of
           query i with key j, divided by sqrt(C / n_head).
           Shape (B, n_head, T, T).
        4. Causality: position i may only look at positions j <= i. Set
           every score with j > i to -infinity.
        5. Softmax over j turns scores into weights that sum to 1.
        6. Output for position i = weighted sum of the values.
        7. Merge the heads back to (B, T, C) and apply self.proj.
        """
        raise NotImplementedError  # TODO step 3


# --------------------------------------------------------------------------
# Step 4. The transformer block.
# --------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> (B, T, C). Widen with fc, apply GELU, narrow with proj."""
        raise NotImplementedError  # TODO step 4


class Block(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.ln1 = LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> (B, T, C)

        Two sub-layers, each ADDED to its input (a residual connection), each
        reading a normalised copy of its input ("pre-norm"):
            x = x + attention(ln1(x))
            x = x + mlp(ln2(x))
        """
        raise NotImplementedError  # TODO step 4


# --------------------------------------------------------------------------
# Step 5. The whole model.
# --------------------------------------------------------------------------

class GPT(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)  # token -> vector
        self.wpe = nn.Embedding(cfg.block_size, cfg.d_model)  # position -> vector
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying: one matrix, both jobs

        # Initialisation (supplied). Small random weights, zero biases, and
        # smaller still for the layers that write into the residual stream.
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: (B, T) token ids. targets: (B, T) token ids or None.

        Returns (logits, loss): logits (B, T, V); loss is your
        cross_entropy(logits, targets), or None when targets is None.

        1. Assert T <= cfg.block_size.
        2. x = token embedding of idx + position embedding of 0..T-1.
           (Build the positions on idx's device.)
        3. Run x through every block in order.
        4. Final layer norm, then lm_head gives the logits.
        """
        raise NotImplementedError  # TODO step 5

    # ----------------------------------------------------------------------
    # Step 6. Generation.
    # ----------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Extend idx (B, T) by max_new_tokens tokens. Returns (B, T + max_new_tokens).

        Repeat max_new_tokens times:
        1. Take at most the last cfg.block_size tokens as context.
        2. Run the model; keep only the logits of the final position, (B, V).
        3. If temperature == 0: pick the highest-scoring token (greedy).
           Otherwise: divide the logits by temperature; if top_k is set,
           set every logit below the k-th largest to -infinity; softmax;
           draw one token per row with torch.multinomial.
        4. Append the new token to idx.

        Does not change whether the model is in train or eval mode.
        """
        raise NotImplementedError  # TODO step 6
