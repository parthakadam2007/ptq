"""
Pipeline orchestrator: one function to quantize, evaluate, and report.

Usage (Python API):
    from llm_ptq.pipeline import run_pipeline
    run_pipeline("configs/gptq_llama_4bit.yaml")

Usage (CLI):
    python -m llm_ptq.pipeline --config configs/gptq_llama_4bit.yaml
"""

from __future__ import annotations

import argparse
import logging
import time
import yaml
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_ptq.calib.dataset import CalibConfig, load_calibration_data
from llm_ptq.calib.selector import CalibrationSelector, SelectionStrategy
from llm_ptq.quantize.base import QuantConfig
from llm_ptq.quantize.rtn import RTNQuantizer
from llm_ptq.quantize.bnb import BitsAndBytesQuantizer
from llm_ptq.quantize.gptq import GPTQQuantizer
from llm_ptq.quantize.awq import AWQQuantizer
from llm_ptq.eval.perplexity import compute_perplexity
from llm_ptq.eval.tasks import run_zero_shot_tasks
from llm_ptq.eval.memory import measure_gpu_memory, measure_model_file_size, compute_compression_ratio
from llm_ptq.eval.speed import measure_throughput
from llm_ptq.eval.reporter import EvalReporter, RunResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_QUANTIZER_MAP = {
    "rtn": RTNQuantizer,
    "bnb_int8": BitsAndBytesQuantizer,
    "bnb_nf4": BitsAndBytesQuantizer,
    "gptq": GPTQQuantizer,
    "awq": AWQQuantizer,
}


def run_pipeline(config_path: str) -> EvalReporter:
    """
    Execute the full PTQ pipeline from a YAML config file.

    Steps:
      1. Load FP16 model and tokenizer.
      2. Build FP16 baseline evaluation.
      3. Load calibration data.
      4. Quantize with the specified method.
      5. Evaluate quantized model.
      6. Save reports.

    Args:
        config_path: Path to a YAML config file (see configs/ for examples).

    Returns:
        EvalReporter with all results.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    model_id: str = cfg["model_id"]
    output_dir: str = cfg.get("output_dir", "results")
    run_baseline: bool = cfg.get("run_fp16_baseline", True)
    tasks: list = cfg.get("eval_tasks", ["hellaswag", "arc_easy", "arc_challenge"])
    device_str: str = cfg.get("device", "auto")

    reporter = EvalReporter(output_dir=output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if device_str == "auto" else torch.device(device_str)

    # ------------------------------------------------------------------
    # Step 1: Load FP16 model
    # ------------------------------------------------------------------
    logger.info("Loading FP16 model: %s", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_dtype = torch.float16 if device.type == "cuda" else torch.float32
    load_device_map = "auto" if device.type == "cuda" else None
    fp16_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=load_dtype,
        device_map=load_device_map,
        trust_remote_code=True,
    )

    # ------------------------------------------------------------------
    # Step 2: FP16 Baseline
    # ------------------------------------------------------------------
    fp16_size_mb: Optional[float] = None
    if run_baseline:
        logger.info("=== FP16 Baseline Evaluation ===")
        fp16_ppl = compute_perplexity(fp16_model, tokenizer, device=device)
        fp16_tasks = run_zero_shot_tasks(model_id, tasks=tasks, device=str(device))
        mem_fp16 = measure_gpu_memory(fp16_model, device=device)
        speed_fp16 = measure_throughput(fp16_model, tokenizer, device=device)

        fp16_size_mb = mem_fp16["weight_memory_mb"]
        baseline = RunResult(
            method="fp16",
            bits=16,
            group_size=-1,
            sym=True,
            act_order=False,
            calib_source="n/a",
            n_calib_samples=0,
            model_id=model_id,
            perplexity=fp16_ppl,
            task_accuracies=fp16_tasks,
            weight_memory_mb=mem_fp16["weight_memory_mb"],
            peak_inference_mb=mem_fp16["peak_inference_mb"],
            model_size_mb=fp16_size_mb,
            compression_ratio=1.0,
            tokens_per_second=speed_fp16["tokens_per_second"],
            latency_first_token_ms=speed_fp16["latency_first_token_ms"],
        )
        reporter.add_run(baseline, is_baseline=True)
        reporter.print_summary()

    # ------------------------------------------------------------------
    # Step 3: Calibration Data
    # ------------------------------------------------------------------
    calib_cfg = cfg.get("calibration", {})
    calib_config = CalibConfig(
        source=calib_cfg.get("source", "c4"),
        n_samples=calib_cfg.get("n_samples", 128),
        seq_len=calib_cfg.get("seq_len", 2048),
        seed=calib_cfg.get("seed", 42),
        custom_path=calib_cfg.get("custom_path", None),
        domain_keywords=calib_cfg.get("domain_keywords", []),
    )

    logger.info("Loading calibration data: %s", calib_config)
    calib_data = load_calibration_data(tokenizer, calib_config)

    # Optional: apply selection strategy
    selection_cfg = cfg.get("calib_selection", {})
    if selection_cfg:
        strategy = SelectionStrategy(selection_cfg.get("strategy", "random"))
        selector = CalibrationSelector(strategy=strategy, seed=calib_config.seed)
        calib_data = selector.select(calib_data, n=calib_config.n_samples)

    # ------------------------------------------------------------------
    # Step 4: Quantize
    # ------------------------------------------------------------------
    quant_cfg_raw = cfg.get("quantization", {})
    quant_config = QuantConfig(
        method=quant_cfg_raw.get("method", "gptq"),
        bits=quant_cfg_raw.get("bits", 4),
        group_size=quant_cfg_raw.get("group_size", 128),
        sym=quant_cfg_raw.get("sym", True),
        act_order=quant_cfg_raw.get("act_order", False),
        damp_percent=quant_cfg_raw.get("damp_percent", 0.01),
        output_dir=output_dir,
        device=device_str,
    )

    quantizer_cls = _QUANTIZER_MAP.get(quant_config.method)
    if quantizer_cls is None:
        raise ValueError(f"Unknown method: {quant_config.method}. Choose from {list(_QUANTIZER_MAP)}")

    quantizer = quantizer_cls(quant_config)

    logger.info("=== Quantizing with method: %s ===", quant_config.method)
    t_start = time.perf_counter()
    quant_model = quantizer.quantize(fp16_model, tokenizer, calib_data)
    quant_time_s = time.perf_counter() - t_start
    logger.info("Quantization finished in %.1f s", quant_time_s)

    # Save quantized checkpoint
    save_path = quantizer.save(quant_model, tokenizer)

    # ------------------------------------------------------------------
    # Step 5: Evaluate Quantized Model
    # ------------------------------------------------------------------
    logger.info("=== Evaluating Quantized Model ===")
    quant_ppl = compute_perplexity(quant_model, tokenizer, device=device)
    quant_tasks = run_zero_shot_tasks(str(save_path), tasks=tasks, device=str(device))
    mem_quant = measure_gpu_memory(quant_model, device=device)
    speed_quant = measure_throughput(quant_model, tokenizer, device=device)
    size_info = measure_model_file_size(str(save_path))

    cr = compute_compression_ratio(
        fp16_size_mb or mem_quant["weight_memory_mb"] * 2,  # estimate if not available
        size_info["weight_files_mb"],
    )

    quant_result = RunResult(
        method=quant_config.method,
        bits=quant_config.bits,
        group_size=quant_config.group_size,
        sym=quant_config.sym,
        act_order=quant_config.act_order,
        calib_source=calib_config.source,
        n_calib_samples=calib_config.n_samples,
        model_id=model_id,
        perplexity=quant_ppl,
        task_accuracies=quant_tasks,
        weight_memory_mb=mem_quant["weight_memory_mb"],
        peak_inference_mb=mem_quant["peak_inference_mb"],
        model_size_mb=size_info["total_size_mb"],
        compression_ratio=cr,
        tokens_per_second=speed_quant["tokens_per_second"],
        latency_first_token_ms=speed_quant["latency_first_token_ms"],
        quantization_time_s=quant_time_s,
    )
    reporter.add_run(quant_result)

    # ------------------------------------------------------------------
    # Step 6: Save Reports
    # ------------------------------------------------------------------
    reporter.save_json("results")
    reporter.save_csv("results")
    reporter.save_markdown("accuracy_drop_report")
    reporter.print_summary()

    logger.info("Pipeline complete. Results in: %s", output_dir)
    return reporter


# ------------------------------------------------------------------
# CLI Entry Point
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LLM PTQ Pipeline")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config file (see configs/ directory).",
    )
    args = parser.parse_args()
    run_pipeline(args.config)


if __name__ == "__main__":
    main()

