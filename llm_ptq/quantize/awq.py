"""
AWQ (Activation-aware Weight Quantization) Quantizer.

Uses the ``awq`` package (llm-awq) which determines per-channel weight
scales by examining activation magnitudes on a calibration set, then
applies INT4 weight quantization without the Hessian overhead of GPTQ.

Reference:
  Lin et al. (2023) "AWQ: Activation-aware Weight Quantization for LLM
  Compression and Acceleration"
  https://arxiv.org/abs/2306.00978

Installation:
  pip install autoawq
  # or
  pip install llm-compressor  (unified interface with AWQ backend)
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from llm_ptq.calib.dataset import CalibrationDataset
from .base import BaseQuantizer, QuantConfig

logger = logging.getLogger(__name__)


class AWQQuantizer(BaseQuantizer):
    """
    AWQ quantizer via the autoawq library.

    AWQ only supports INT4 weight quantization (bits=4).
    group_size typically 64 or 128.
    act_order is implicit in AWQ's activation-search step.
    """

    def __init__(self, config: QuantConfig) -> None:
        super().__init__(config)
        if config.bits != 4:
            logger.warning(
                "AWQ is designed for 4-bit quantization. "
                "Requested bits=%d; overriding to 4.",
                config.bits,
            )
            config.bits = 4

    def quantize(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        calib_data: Optional[CalibrationDataset] = None,
    ) -> PreTrainedModel:
        """
        Run AWQ weight search and quantization.

        Args:
            model: FP16 model. Must be on CUDA for activation search.
            tokenizer: Model tokenizer.
            calib_data: Calibration dataset (required for AWQ).

        Returns:
            AWQ-quantized model.
        """
        if calib_data is None:
            raise ValueError("AWQ requires calibration data. Pass a CalibrationDataset.")

        try:
            from awq import AutoAWQForCausalLM
        except ImportError as e:
            raise ImportError(
                "Install autoawq:\n"
                "  pip install autoawq\n"
                f"Original error: {e}"
            ) from e

        cfg = self.config
        model_path = model.config._name_or_path

        logger.info(
            "AWQ: bits=%d, group_size=%d, model=%s",
            cfg.bits,
            cfg.group_size,
            model_path,
        )

        # AWQ library manages its own model loading; release current model
        del model
        torch.cuda.empty_cache()

        # Load model through AWQ's interface
        awq_model = AutoAWQForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            safetensors=True,
        )

        quant_config = {
            "zero_point": not cfg.sym,
            "q_group_size": cfg.group_size,
            "w_bit": cfg.bits,
            "version": "GEMM",
        }

        calib_texts = self._build_awq_calib(calib_data, tokenizer)

        logger.info("Starting AWQ calibration and quantization…")
        awq_model.quantize(
            tokenizer,
            quant_config=quant_config,
            calib_data=calib_texts,
        )
        logger.info("AWQ quantization complete.")

        # Return the underlying HF model
        return awq_model.model

    # ------------------------------------------------------------------

    def _build_awq_calib(
        self,
        calib_data: CalibrationDataset,
        tokenizer: PreTrainedTokenizer,
    ):
        """Decode token IDs back to text strings for AWQ's calib interface."""
        texts = []
        for item in calib_data:
            ids = item["input_ids"].tolist()
            text = tokenizer.decode(ids, skip_special_tokens=True)
            texts.append(text)
        return texts

