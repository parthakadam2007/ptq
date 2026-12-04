"""
Tests for RTN quantizer.
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock

from llm_ptq.quantize.rtn import RTNQuantizer, _quantize_tensor
from llm_ptq.quantize.base import QuantConfig


# ---------------------------------------------------------------------------
# _quantize_tensor
# ---------------------------------------------------------------------------

class TestQuantizeTensor:
    def _rand_weight(self, out=32, inp=64):
        return torch.randn(out, inp)

    def test_output_shape_preserved(self):
        w = self._rand_weight(16, 32)
        q = _quantize_tensor(w, bits=8, group_size=32, sym=True)
        assert q.shape == w.shape

    def test_dtype_preserved(self):
        w = self._rand_weight().half()
        q = _quantize_tensor(w, bits=4, group_size=128, sym=True)
        assert q.dtype == torch.float16

    def test_values_within_representable_range_sym(self):
        """Dequantized values should stay within the original min/max."""
        w = torch.randn(8, 64)
        q = _quantize_tensor(w, bits=8, group_size=64, sym=True)
        # After dequant, values should be close to originals (within quantization error)
        assert q.abs().max() <= w.abs().max() * 1.01 + 1e-4

    @pytest.mark.parametrize("bits", [4, 8])
    @pytest.mark.parametrize("sym", [True, False])
    @pytest.mark.parametrize("group_size", [32, 64, -1])
    def test_no_nan_or_inf(self, bits, sym, group_size):
        w = torch.randn(32, 128)
        q = _quantize_tensor(w, bits=bits, group_size=group_size, sym=sym)
        assert not torch.isnan(q).any()
        assert not torch.isinf(q).any()

    def test_per_channel_group_minus1(self):
        w = torch.randn(4, 64)
        q = _quantize_tensor(w, bits=8, group_size=-1, sym=True)
        assert q.shape == (4, 64)

    def test_zero_weight_quantizes_to_zero(self):
        w = torch.zeros(8, 32)
        q = _quantize_tensor(w, bits=4, group_size=32, sym=True)
        assert (q == 0).all()


# ---------------------------------------------------------------------------
# RTNQuantizer
# ---------------------------------------------------------------------------

class TestRTNQuantizer:
    def _make_config(self, bits=4, group_size=128, sym=True):
        return QuantConfig(method="rtn", bits=bits, group_size=group_size, sym=sym)

    def _make_small_model(self):
        """Return a tiny model with two Linear layers."""
        model = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
        )
        return model

    def test_quantize_does_not_change_model_structure(self):
        cfg = self._make_config()
        quantizer = RTNQuantizer(cfg)
        model = self._make_small_model()
        quant_model = quantizer.quantize(model, tokenizer=MagicMock())
        # Same number of parameters
        assert sum(1 for _ in quant_model.parameters()) == sum(1 for _ in model.parameters())

    def test_weights_are_modified(self):
        """RTN should change weight values (quantization error ≠ 0 for random weights)."""
        cfg = self._make_config(bits=4)
        quantizer = RTNQuantizer(cfg)
        model = self._make_small_model()
        original = model[0].weight.data.clone()
        quantizer.quantize(model, tokenizer=MagicMock())
        # Weights should differ (quantization introduces error)
        assert not torch.equal(model[0].weight.data, original)

    def test_int8_closer_to_original_than_int4(self):
        """INT8 quantization should be more accurate than INT4."""
        w = torch.randn(32, 128)
        q4 = _quantize_tensor(w, bits=4, group_size=128, sym=True)
        q8 = _quantize_tensor(w, bits=8, group_size=128, sym=True)
        err4 = (w - q4).abs().mean().item()
        err8 = (w - q8).abs().mean().item()
        assert err8 < err4, f"Expected INT8 error < INT4 error, got {err8:.4f} vs {err4:.4f}"

    def test_calib_data_ignored(self, caplog):
        import logging
        cfg = self._make_config()
        quantizer = RTNQuantizer(cfg)
        model = self._make_small_model()
        mock_calib = MagicMock()
        with caplog.at_level(logging.WARNING):
            quantizer.quantize(model, tokenizer=MagicMock(), calib_data=mock_calib)
        assert "ignoring calib_data" in caplog.text.lower()

