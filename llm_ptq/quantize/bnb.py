"""
BitsAndBytes (bnb) Quantizer.

Wraps Hugging Face Transformers + bitsandbytes for:
  - INT8 (LLM.int8())   : load_in_8bit=True
  - NF4  (QLoRA style)  : load_in_4bit=True, bnb_4bit_quant_type="nf4"

Because bitsandbytes performs quantization at load time, this quantizer
re-loads the model from its original checkpoint with the desired bnb config.

Reference:
  Dettmers et al. (2022) "LLM.int8()"
  Dettmers et al. (2023) "QLoRA"
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from llm_ptq.calib.dataset import CalibrationDataset
from .base import BaseQuantizer, QuantConfig

logger = logging.getLogger(__name__)


class BitsAndBytesQuantizer(BaseQuantizer):
    """
    Load a model with bitsandbytes INT8 or NF4 quantization.

    The ``model`` argument passed to ``quantize()`` is used only to extract
    the model name/path; the actual quantized model is re-loaded from disk.

    Supported methods (set via config.method):
        - ``bnb_int8``: 8-bit LLM.int8() quantization.
        - ``bnb_nf4``:  4-bit NormalFloat4 (QLoRA) quantization.
    """

    def __init__(self, config: QuantConfig) -> None:
        super().__init__(config)
        if config.method not in ("bnb_int8", "bnb_nf4"):
            raise ValueError(
                f"BitsAndBytesQuantizer expects method 'bnb_int8' or 'bnb_nf4', "
                f"got '{config.method}'."
            )

    def quantize(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        calib_data: Optional[CalibrationDataset] = None,
    ) -> PreTrainedModel:
        """
        Re-load the model with bitsandbytes quantization enabled.

        Args:
            model: Original FP16 model (used to retrieve its name_or_path).
            tokenizer: Tokenizer (passed through unchanged).
            calib_data: Ignored (bnb quantizes at load time).

        Returns:
            Quantized model loaded via bitsandbytes.
        """
        if calib_data is not None:
            logger.warning("bitsandbytes does not use calibration data; ignoring calib_data.")

        model_path = model.config._name_or_path  # e.g. "meta-llama/Llama-2-7b-hf"
        bnb_config = self._build_bnb_config()

        logger.info(
            "Loading %s with bitsandbytes config: %s",
            model_path,
            bnb_config,
        )

        # Free original model memory before loading quantized version
        original_device = next(model.parameters()).device
        del model
        torch.cuda.empty_cache()

        quantized_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

        logger.info("bitsandbytes quantization complete.")
        return quantized_model

    # ------------------------------------------------------------------

    def _build_bnb_config(self) -> BitsAndBytesConfig:
        """Construct the BitsAndBytesConfig for INT8 or NF4."""
        if self.config.method == "bnb_int8":
            return BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0,  # outlier threshold (Dettmers et al.)
            )
        else:  # bnb_nf4
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,  # nested quantization for scales
                bnb_4bit_compute_dtype=torch.float16,
            )

