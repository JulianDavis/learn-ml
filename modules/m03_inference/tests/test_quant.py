"""Module 3, step 6: quantisation by hand.

    ./lab pytest modules/m03_inference -k step6
"""

import pytest
import torch

from modules.m03_inference import quant


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_step6_quantize_range_and_type(bits):
    w = torch.randn(64, 32)
    q, scale = quant.quantize(w, bits)
    limit = 2 ** (bits - 1) - 1
    assert q.dtype == torch.int8 and q.shape == w.shape
    assert q.abs().max().item() == limit, "the largest weight should use the largest code"
    assert scale.dim() == 0
    assert scale.item() == pytest.approx(w.abs().max().item() / limit, rel=1e-5)


@pytest.mark.parametrize("bits", [8, 6, 4, 3])
def test_step6_round_trip_error_is_at_most_half_a_step(bits):
    w = torch.randn(64, 32)
    q, scale = quant.quantize(w, bits)
    back = quant.dequantize(q, scale)
    assert back.dtype == torch.float32
    assert (back - w).abs().max().item() <= scale.item() / 2 + 1e-6


def test_step6_exact_values_survive():
    w = torch.tensor([-7.0, -3.0, 0.0, 2.0, 7.0])
    q, scale = quant.quantize(w, 4)  # L = 7, so scale = 1
    assert q.tolist() == [-7, -3, 0, 2, 7]
    assert torch.equal(quant.dequantize(q, scale), w)


def test_step6_all_zero_tensor():
    q, scale = quant.quantize(torch.zeros(3, 3), 8)
    assert scale.item() == 1.0
    assert torch.equal(quant.dequantize(q, scale), torch.zeros(3, 3))


def test_step6_fewer_bits_means_more_error():
    w = torch.randn(256, 256)
    errors = []
    for bits in (8, 6, 4, 2):
        q, scale = quant.quantize(w, bits)
        errors.append((quant.dequantize(q, scale) - w).pow(2).mean().item())
    assert errors == sorted(errors)
    assert errors[0] < 1e-3 * errors[-1]


def test_step6_quantize_rows_shapes_and_scales():
    w = torch.randn(8, 16)
    q, scale = quant.quantize_rows(w, 4)
    assert q.dtype == torch.int8 and q.shape == (8, 16)
    assert scale.shape == (8, 1)
    assert torch.allclose(scale[:, 0], w.abs().amax(dim=1) / 7)
    assert (q.abs().amax(dim=1) == 7).all(), "every row should use its largest code"
    assert (quant.dequantize(q, scale) - w).abs().max().item() <= scale.max().item() / 2 + 1e-6


def test_step6_quantize_rows_handles_a_zero_row():
    w = torch.randn(4, 8)
    w[2] = 0
    q, scale = quant.quantize_rows(w, 8)
    assert scale[2, 0].item() == 1.0
    assert torch.isfinite(quant.dequantize(q, scale)).all()


def test_step6_per_row_scales_beat_one_scale_when_rows_differ():
    # Rows whose sizes span three orders of magnitude, as in real layers.
    w = torch.randn(64, 128) * torch.logspace(-2, 1, 64)[:, None]

    def relative_error(back):
        return ((back - w).norm(dim=1) / w.norm(dim=1)).mean().item()

    whole = relative_error(quant.dequantize(*quant.quantize(w, 4)))
    rows = relative_error(quant.dequantize(*quant.quantize_rows(w, 4)))
    assert rows < 0.25 * whole, f"per-row {rows:.3f} versus per-tensor {whole:.3f}"
