"""
Zero-shot task evaluation via lm-evaluation-harness.

Supports: HellaSwag, ARC-Easy, ARC-Challenge, WinoGrande, MMLU (subset).
All tasks use the same fixed few-shot count and prompt format across methods
to ensure fair comparison.

Installation:
  pip install lm-eval
"""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Tasks to evaluate by default (keep manageable for iteration speed)
DEFAULT_TASKS = ["hellaswag", "arc_easy", "arc_challenge"]

# Fixed evaluation settings — do NOT change between model variants
FIXED_NUM_FEWSHOT = 0          # 0-shot for consistency
FIXED_BATCH_SIZE = 8
FIXED_MAX_BATCH_SIZE = 16


def run_zero_shot_tasks(
    model_path: str,
    tasks: List[str] = DEFAULT_TASKS,
    num_fewshot: int = FIXED_NUM_FEWSHOT,
    batch_size: int = FIXED_BATCH_SIZE,
    device: str = "cuda",
    output_dir: Optional[str] = None,
    extra_args: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    Run lm-evaluation-harness on the given model checkpoint.

    Uses subprocess to call ``lm_eval`` CLI, which handles model loading
    independently.  This is the most reliable way to use lm-eval with
    quantized models that may need special loading args.

    Args:
        model_path: Path to HuggingFace model directory or model ID.
        tasks: List of task names (lm-eval task names).
        num_fewshot: Number of few-shot examples (fixed for fair comparison).
        batch_size: Evaluation batch size.
        device: Device string ('cuda', 'cpu', 'cuda:0', etc.).
        output_dir: If set, lm-eval JSON results are saved here.
        extra_args: Additional CLI args passed to lm_eval.

    Returns:
        Dict mapping task name → accuracy (0–1 float).
    """
    if not tasks:
        return {}

    if importlib.util.find_spec("lm_eval") is None:
        logger.warning("lm-eval is not installed; skipping zero-shot task evaluation.")
        return {}

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="lm_eval_")

    dtype_arg = "float32" if str(device).startswith("cpu") else "float16"
    task_str = ",".join(tasks)
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model_path},dtype={dtype_arg}",
        "--tasks", task_str,
        "--num_fewshot", str(num_fewshot),
        "--batch_size", str(batch_size),
        "--device", device,
        "--output_path", output_dir,
        "--log_samples",
    ]

    if extra_args:
        for k, v in extra_args.items():
            cmd += [f"--{k}", str(v)]

    logger.info("Running lm-eval: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error("lm-eval failed:\nSTDOUT: %s\nSTDERR: %s", result.stdout, result.stderr)
        raise RuntimeError(f"lm-eval exited with code {result.returncode}")

    return _parse_lm_eval_results(output_dir, tasks)


def _parse_lm_eval_results(output_dir: str, tasks: List[str]) -> Dict[str, float]:
    """Parse lm-eval JSON output and return {task: accuracy} dict."""
    out_path = Path(output_dir)
    json_files = sorted(out_path.glob("results_*.json"), key=lambda p: p.stat().st_mtime)

    if not json_files:
        raise FileNotFoundError(f"No lm-eval result JSON found in {output_dir}")

    with open(json_files[-1]) as f:
        data = json.load(f)

    results: Dict[str, float] = {}
    for task in tasks:
        task_data = data.get("results", {}).get(task, {})
        # lm-eval v0.4+ uses "acc,none"; fallback to "acc"
        acc = task_data.get("acc,none", task_data.get("acc", None))
        if acc is not None:
            results[task] = float(acc)
            logger.info("Task %-20s: %.4f", task, acc)
        else:
            logger.warning("Could not parse accuracy for task '%s'", task)

    return results

