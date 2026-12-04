"""
Throughput measurement: tokens per second.

Measures decode speed (autoregressive generation) which is the
bottleneck for most LLM inference workloads.

Quantization compresses memory but does NOT always improve speed —
this must be measured explicitly for each backend and hardware.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def measure_throughput(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt: str = "The quick brown fox jumps over the lazy dog",
    n_new_tokens: int = 128,
    n_runs: int = 5,
    warmup_runs: int = 2,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Measure decode throughput in tokens per second.

    Args:
        model: Model to benchmark (FP16 or quantized).
        tokenizer: Tokenizer to encode the prompt.
        prompt: Prompt string for the benchmark.
        n_new_tokens: Number of tokens to generate per run.
        n_runs: Number of timed measurement runs.
        warmup_runs: Number of un-timed warm-up runs (GPU warm-up).
        device: Inference device; inferred from model if None.

    Returns:
        Dict with:
            - ``tokens_per_second``: Mean decode throughput.
            - ``latency_first_token_ms``: Time to first token (prefill latency).
            - ``mean_run_ms``: Mean total generation time per run (ms).
            - ``std_run_ms``: Standard deviation across runs.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    def _generate_once():
        with torch.no_grad():
            t0 = time.perf_counter()
            out = model.generate(
                **inputs,
                max_new_tokens=n_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                use_cache=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
        n_generated = out.shape[1] - inputs["input_ids"].shape[1]
        return t1 - t0, n_generated

    # Warm-up
    for _ in range(warmup_runs):
        _generate_once()

    # First-token latency (prefill)  — single forward pass with no generation
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    t_prefill_start = time.perf_counter()
    with torch.no_grad():
        _ = model(**inputs)
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    ttft_ms = (time.perf_counter() - t_prefill_start) * 1000

    # Timed runs
    times = []
    total_tokens = []
    for _ in range(n_runs):
        elapsed, n_tok = _generate_once()
        times.append(elapsed)
        total_tokens.append(n_tok)

    mean_elapsed = sum(times) / len(times)
    std_elapsed = (sum((t - mean_elapsed) ** 2 for t in times) / len(times)) ** 0.5
    mean_tokens = sum(total_tokens) / len(total_tokens)
    tps = mean_tokens / mean_elapsed if mean_elapsed > 0 else 0.0

    result = {
        "tokens_per_second": tps,
        "latency_first_token_ms": ttft_ms,
        "mean_run_ms": mean_elapsed * 1000,
        "std_run_ms": std_elapsed * 1000,
    }

    logger.info(
        "Throughput: %.1f tok/s | TTFT: %.1f ms | mean run: %.1f ± %.1f ms",
        tps,
        ttft_ms,
        mean_elapsed * 1000,
        std_elapsed * 1000,
    )
    return result

