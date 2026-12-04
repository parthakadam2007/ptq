"""
Quick-start script: run the full baseline evaluation only (no GPU quantization needed).
Useful for smoke-testing the eval harness before running expensive quantization jobs.

Usage:
    python scripts/run_baseline.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

from __future__ import annotations

import argparse
import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_ptq.eval.perplexity import compute_perplexity
from llm_ptq.eval.memory import measure_gpu_memory, _param_memory_mb
from llm_ptq.eval.speed import measure_throughput
from llm_ptq.eval.reporter import EvalReporter, RunResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="FP16 baseline evaluator")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path.")
    parser.add_argument("--output", default="results/fp16_baseline", help="Output directory.")
    parser.add_argument("--skip-speed", action="store_true", help="Skip throughput measurement.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    logger.info("Loading model: %s", args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    logger.info("=== Perplexity ===")
    ppl = compute_perplexity(model, tokenizer, device=device)

    logger.info("=== Memory ===")
    mem = measure_gpu_memory(model, device=device)

    speed = {"tokens_per_second": None, "latency_first_token_ms": None}
    if not args.skip_speed:
        logger.info("=== Speed ===")
        speed = measure_throughput(model, tokenizer, device=device)

    reporter = EvalReporter(output_dir=args.output)
    result = RunResult(
        method="fp16",
        bits=16,
        group_size=-1,
        sym=True,
        act_order=False,
        calib_source="n/a",
        n_calib_samples=0,
        model_id=args.model,
        perplexity=ppl,
        weight_memory_mb=mem["weight_memory_mb"],
        peak_inference_mb=mem["peak_inference_mb"],
        model_size_mb=mem["weight_memory_mb"],
        compression_ratio=1.0,
        tokens_per_second=speed["tokens_per_second"],
        latency_first_token_ms=speed["latency_first_token_ms"],
    )
    reporter.add_run(result, is_baseline=True)
    reporter.save_json("fp16_baseline")
    reporter.save_markdown("fp16_baseline")
    reporter.print_summary()


if __name__ == "__main__":
    main()

