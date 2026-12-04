"""
Abstract base class for all quantizers.
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from llm_ptq.calib.dataset import CalibrationDataset

logger = logging.getLogger(__name__)


@dataclass
class QuantConfig:
    """Unified quantization configuration shared across all methods."""

    method: str = "gptq"
    """Quantization method: rtn | bnb_int8 | bnb_nf4 | gptq | awq."""

    bits: int = 4
    """Target bit-width: 4 or 8."""

    group_size: int = 128
    """Group size for sub-channel quantization. -1 = per-channel."""

    sym: bool = True
    """Symmetric (True) or asymmetric (False) quantization."""

    act_order: bool = False
    """GPTQ/AWQ: re-order columns by descending activation magnitude."""

    desc_act: bool = False
    """Alias for act_order used by some GPTQ libs."""

    damp_percent: float = 0.01
    """GPTQ: Hessian damping percentage."""

    # Output
    output_dir: str = "quantized_models"
    """Directory to save quantized checkpoints."""

    # Runtime
    device: str = "auto"
    """Device placement: 'auto', 'cuda', 'cpu'."""

    seed: int = 42
    """Seed for any stochastic operations."""

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


class BaseQuantizer(abc.ABC):
    """
    Abstract quantizer interface.

    Subclasses implement ``quantize()`` for their specific backend.
    """

    def __init__(self, config: QuantConfig) -> None:
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    @abc.abstractmethod
    def quantize(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        calib_data: Optional[CalibrationDataset] = None,
    ) -> PreTrainedModel:
        """
        Quantize ``model`` and return the quantized model.

        Args:
            model: FP16/BF16 model to quantize.
            tokenizer: Corresponding tokenizer.
            calib_data: Calibration dataset (required for data-aware methods).

        Returns:
            Quantized model.
        """
        ...

    def save(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer) -> Path:
        """Save quantized model and tokenizer to output_dir."""
        out = Path(self.config.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        self.logger.info("Saved quantized model to %s", out)
        return out

    def _get_device(self) -> torch.device:
        """Resolve device string to a torch.device."""
        if self.config.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.config.device)

    def compression_ratio(self, fp16_bytes: int, quant_bytes: int) -> float:
        """Return the raw memory compression ratio."""
        return fp16_bytes / quant_bytes if quant_bytes > 0 else float("inf")

