"""Module 3, step 6: quantisation by hand.

A model's weights are 32-bit floats. Quantisation stores each one in fewer
bits: an integer plus a shared scale factor. In C terms it is fixed-point
arithmetic, with the scale chosen per tensor (or per row) from the data.

    stored:   q      a small signed integer per weight
              scale  one float for the whole tensor (or one per row)
    used as:  w' = q * scale

    ./lab pytest modules/m03_inference -k step6

With `bits` bits the integers run from -L to +L, where L = 2**(bits-1) - 1
(so 127 for 8 bits, 7 for 4 bits). This symmetric scheme wastes one code
but keeps zero exactly representable.
"""

from __future__ import annotations

import torch


def quantize(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantise a whole tensor with one scale.

    scale = max(|w|) / L          (a 0-dimensional tensor)
    q     = round(w / scale), as int8, every value within [-L, L]

    If w is all zeros, use scale = 1 so nothing divides by zero.
    Returns (q, scale). bits is between 2 and 8.
    """
    raise NotImplementedError  # TODO step 6


def quantize_rows(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantise a 2-D tensor with a separate scale for every row.

    w: (rows, cols). Each row uses its own max(|row|) / L.
    Returns (q, scale) with q (rows, cols) int8 and scale (rows, 1) float,
    so that q * scale broadcasts. All-zero rows get scale 1.

    In a linear layer each row of the weight matrix produces one output, and
    rows can differ a lot in magnitude. One scale for all of them is set by
    the largest row and wastes precision on the rest.
    """
    raise NotImplementedError  # TODO step 6


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Back to float32: q * scale."""
    raise NotImplementedError  # TODO step 6
