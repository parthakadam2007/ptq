"""
GPTQ Quantizer.

Uses the ``optimum`` library (``optimum.gptq``) which wraps AutoGPTQ.
Performs layer-by-layer quantization using the Hessian-based GPTQ algorithm.

Reference:
  Frantar et al. (2022) "GPTQ: Accurate Post-Training Quantization for
  Generative Pre-trained Transformers"
  https://arxiv.org/abs/2210.17323

Installation:
  pip install optimum auto-gptq
  # or
  pip install llm-compressor  (newer unified interface)
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizer

from llm_ptq.calib.dataset import CalibrationDataset
from .base import BaseQuantizer, QuantConfig

logger = logging.getLogger(__name__)


class GPTQQuantizer(BaseQuantizer):
    """
    GPTQ quantizer via Hugging Face Optimum.

    Key parameters (all from QuantConfig):
        bits:        4 or 8
        group_size:  32 / 64 / 128 / -1 (per-channel)
        sym:         symmetric quantization
        act_order:   True → re-order columns by activation magnitude (desc_act)
        damp_percent: Hessian damping coefficient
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
        Run GPTQ layer-by-layer quantization.

        Args:
            model: FP16 model loaded on CPU or GPU.
            tokenizer: Model tokenizer.
            calib_data: Calibration dataset (required for GPTQ).

        Returns:
            Quantized model with GPTQ-compressed weights.
        """
        if calib_data is None:
            raise ValueError("GPTQ requires calibration data. Pass a CalibrationDataset.")

        try:
            from optimum.gptq import GPTQQuantizer as OptimumGPTQ
            from optimum.gptq.data_utils import get_dataset as optimum_get_dataset
        except ImportError as e:
            raise ImportError(
                "Install optimum and auto-gptq:\n"
                "  pip install optimum auto-gptq\n"
                f"Original error: {e}"
            ) from e

        cfg = self.config
        logger.info(
            "GPTQ: bits=%d, group_size=%d, sym=%s, act_order=%s, damp=%.3f",
            cfg.bits,
            cfg.group_size,
            cfg.sym,
            cfg.act_order,
            cfg.damp_percent,
        )

        # Build tokenized calibration list (GPTQ expects List[List[int]])
        calib_sequences = self._build_gptq_dataset(calib_data, tokenizer)

        quantizer = OptimumGPTQ(
            bits=cfg.bits,
            group_size=cfg.group_size,
            sym=cfg.sym,
            desc_act=cfg.act_order,
            damp_percent=cfg.damp_percent,
            dataset=calib_sequences,
            tokenizer=tokenizer,
        )

        logger.info("Starting GPTQ quantization (this may take several minutes)…")
        quantized_model = quantizer.quantize_model(model, tokenizer)
        logger.info("GPTQ quantization complete.")
        return quantized_model

    # ------------------------------------------------------------------

    def _build_gptq_dataset(
        self,
        calib_data: CalibrationDataset,
        tokenizer: PreTrainedTokenizer,
    ):
        """
        Convert CalibrationDataset to the format expected by OptimumGPTQ.

        Returns a list of token-id lists.
        """
        sequences = []
        for item in calib_data:
            ids: torch.Tensor = item["input_ids"]
            sequences.append(ids.tolist())
        return sequences

