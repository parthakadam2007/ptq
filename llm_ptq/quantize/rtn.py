"""
Round-To-Nearest (RTN) Quantizer.

The simplest baseline: quantize each weight tensor independently
using uniform min-max scaling. No calibration data needed.

Supports:
  - INT8 (bits=8)  symmetric and asymmetric
  - INT4 (bits=4)  symmetric and asymmetric
  - per-channel (group_size=-1) and sub-channel (group_size=N)
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from transformers import PreTrainedModel, PreTrainedTokenizer

from llm_ptq.calib.dataset import CalibrationDataset
from .base import BaseQuantizer, QuantConfig

logger = logging.getLogger(__name__)


def _quantize_tensor(
    weight: torch.Tensor,
    bits: int,
    group_size: int,
    sym: bool,
) -> torch.Tensor:
    """
    Quantize a 2-D weight matrix with RTN (round-to-nearest).

    Args:
        weight: Float weight tensor of shape [out, in].
        bits: Target bit-width (4 or 8).
        group_size: Size of quantization groups along the input dimension.
                    -1 means per-channel (whole row is one group).
        sym: True for symmetric, False for asymmetric quantization.

    Returns:
        Dequantized weight tensor (same dtype as input) — the in-memory
        representation is FP16 but values are rounded to the quantization grid.
    """
    orig_dtype = weight.dtype
    w = weight.float()  # work in FP32 for precision

    out_features, in_features = w.shape
    qmin = -(2 ** (bits - 1)) if sym else 0
    qmax = 2 ** (bits - 1) - 1 if sym else 2**bits - 1

    # Determine groups
    if group_size == -1:
        groups = [w]  # per-channel: each row is one group
        gs = in_features
    else:
        gs = group_size
        n_groups = (in_features + gs - 1) // gs
        groups = [w[:, i * gs : (i + 1) * gs] for i in range(n_groups)]

    quantized_parts = []
    for g in groups:
        if sym:
            max_abs = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            scale = max_abs / qmax
            q = (g / scale).round().clamp(qmin, qmax)
            dq = q * scale
        else:
            g_min = g.amin(dim=1, keepdim=True)
            g_max = g.amax(dim=1, keepdim=True)
            scale = (g_max - g_min).clamp(min=1e-8) / (qmax - qmin)
            zero_point = qmin - g_min / scale
            q = (g / scale + zero_point).round().clamp(qmin, qmax)
            dq = (q - zero_point) * scale
        quantized_parts.append(dq)

    result = torch.cat(quantized_parts, dim=1)[:, :in_features]
    return result.to(orig_dtype)


class RTNQuantizer(BaseQuantizer):
    """
    Round-To-Nearest quantizer — the naive post-training baseline.

    No calibration data is required.  Simply iterates over all Linear
    layers and replaces weights with their quantized approximation.
    """

    def __init__(self, config: QuantConfig) -> None:
        super().__init__(config)

    def quantize(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        calib_data: Optional[CalibrationDataset] = None,
    ) -> PreTrainedModel:
        """
        Apply RTN quantization to all nn.Linear layers in-place.

        Args:
            model: FP16 model.
            tokenizer: Tokenizer (unused; kept for API consistency).
            calib_data: Ignored for RTN.

        Returns:
            The same model with quantized weight tensors.
        """
        if calib_data is not None:
            logger.warning("RTN does not use calibration data; ignoring calib_data.")

        bits = self.config.bits
        group_size = self.config.group_size
        sym = self.config.sym

        logger.info(
            "RTN quantization: bits=%d, group_size=%d, sym=%s",
            bits,
            group_size,
            sym,
        )

        n_quantized = 0
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            w = module.weight.data
            if w.dim() != 2:
                logger.debug("Skipping non-2D weight in %s", name)
                continue

            module.weight.data = _quantize_tensor(w, bits, group_size, sym)
            n_quantized += 1

        logger.info("RTN: quantized %d linear layers.", n_quantized)
        return model

