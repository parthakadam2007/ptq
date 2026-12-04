"""
GPU memory measurement utilities.

Tracks peak GPU VRAM used during inference, distinguishing model weights
from activations.  Also computes model file size on disk.
"""

from __future__ import annotations

import gc
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import torch
from transformers import PreTrainedModel

logger = logging.getLogger(__name__)


def measure_gpu_memory(
    model: PreTrainedModel,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Measure GPU memory used by the model (weights + KV cache during inference).

    Runs a dummy forward pass with a short sequence to capture activation peak.

    Args:
        model: The model to measure.
        device: Device to measure on; inferred from model parameters if None.

    Returns:
        Dict with keys:
            - ``weight_memory_mb``:  Memory for model parameters only.
            - ``peak_inference_mb``: Peak VRAM during a short forward pass.
            - ``reserved_mb``:       Total VRAM reserved by PyTorch allocator.
    """
    if device is None:
        device = next(model.parameters()).device

    if device.type != "cuda":
        logger.warning("GPU memory measurement only works on CUDA. Returning zeros.")
        return {
            "weight_memory_mb": _param_memory_mb(model),
            "peak_inference_mb": 0.0,
            "reserved_mb": 0.0,
        }

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    weight_mem = _param_memory_mb(model)

    # Short dummy forward pass
    dummy_ids = torch.ones((1, 64), dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        _ = model(input_ids=dummy_ids)

    torch.cuda.synchronize(device)
    peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2
    reserved_mb = torch.cuda.memory_reserved(device) / 1024**2

    logger.info(
        "GPU memory — weights: %.1f MB | peak inference: %.1f MB | reserved: %.1f MB",
        weight_mem,
        peak_mb,
        reserved_mb,
    )
    return {
        "weight_memory_mb": weight_mem,
        "peak_inference_mb": peak_mb,
        "reserved_mb": reserved_mb,
    }


def measure_model_file_size(output_dir: str) -> dict:
    """
    Compute the total size of model files on disk (weights + config).

    Args:
        output_dir: Directory where the quantized model was saved.

    Returns:
        Dict with:
            - ``total_size_mb``: Total file size in MB.
            - ``weight_files_mb``: Size of .bin / .safetensors weight files.
    """
    dirpath = Path(output_dir)
    weight_ext = {".bin", ".safetensors", ".pt", ".pth"}

    total_bytes = 0
    weight_bytes = 0
    for f in dirpath.rglob("*"):
        if f.is_file():
            sz = f.stat().st_size
            total_bytes += sz
            if f.suffix in weight_ext:
                weight_bytes += sz

    result = {
        "total_size_mb": total_bytes / 1024**2,
        "weight_files_mb": weight_bytes / 1024**2,
    }
    logger.info(
        "Model file size — total: %.1f MB | weights: %.1f MB",
        result["total_size_mb"],
        result["weight_files_mb"],
    )
    return result


def compute_compression_ratio(fp16_size_mb: float, quant_size_mb: float) -> float:
    """
    True compression ratio = fp16_size / quant_size.

    NOTE: quant_size must include scales, zero-points, and all metadata —
    not just the raw quantized weights.

    Args:
        fp16_size_mb: FP16 model size in MB.
        quant_size_mb: Quantized model size in MB (including overhead).

    Returns:
        Compression ratio ≥ 1.0.
    """
    if quant_size_mb <= 0:
        return float("inf")
    ratio = fp16_size_mb / quant_size_mb
    logger.info("Compression ratio: %.2f× (%.1f MB → %.1f MB)", ratio, fp16_size_mb, quant_size_mb)
    return ratio


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _param_memory_mb(model: PreTrainedModel) -> float:
    """Sum of bytes used by all model parameters and buffers."""
    total = sum(p.nelement() * p.element_size() for p in model.parameters())
    total += sum(b.nelement() * b.element_size() for b in model.buffers())
    return total / 1024**2

