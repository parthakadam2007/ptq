"""
Sweep runner: run the pipeline over a grid of configurations.

Reads a sweep YAML file that defines a base config and a parameter grid,
executes each combination, and aggregates results into a single report.

Usage:
    python -m llm_ptq.sweep --config configs/sweep_gptq.yaml
"""

from __future__ import annotations

import argparse
import copy
import itertools
import logging
import yaml
from pathlib import Path
from typing import Any, Dict, List

from llm_ptq.pipeline import run_pipeline
from llm_ptq.eval.reporter import EvalReporter

logger = logging.getLogger(__name__)


def run_sweep(sweep_config_path: str) -> EvalReporter:
    """
    Execute a grid sweep over quantization hyperparameters.

    The sweep YAML must have:
        base_config: <path to base YAML config>
        grid:
            quantization.bits: [4, 8]
            quantization.group_size: [64, 128]
            calibration.n_samples: [128, 256]
            ...  (any dot-separated key path into the config)

    Each grid combination produces one pipeline run.

    Args:
        sweep_config_path: Path to sweep YAML.

    Returns:
        EvalReporter aggregating all sweep runs.
    """
    with open(sweep_config_path) as f:
        sweep_cfg = yaml.safe_load(f)

    base_path_raw = sweep_cfg["base_config"]
    grid: Dict[str, List[Any]] = sweep_cfg["grid"]

    candidates = [
        Path(base_path_raw),
        Path(sweep_config_path).resolve().parent / base_path_raw,
        Path(__file__).resolve().parent / base_path_raw,
        Path(__file__).resolve().parent / "configs" / Path(base_path_raw).name,
    ]
    base_path = next((p for p in candidates if p.exists()), Path(base_path_raw))

    with open(base_path) as f:
        base_config = yaml.safe_load(f)

    keys = list(grid.keys())
    values = list(grid.values())
    combinations = list(itertools.product(*values))

    logger.info(
        "Starting sweep: %d combinations over keys %s",
        len(combinations),
        keys,
    )

    sweep_reporter = EvalReporter(output_dir=base_config.get("output_dir", "results"))

    for i, combo in enumerate(combinations):
        logger.info("=== Sweep run %d/%d ===", i + 1, len(combinations))
        run_cfg = copy.deepcopy(base_config)

        for key, val in zip(keys, combo):
            _set_nested(run_cfg, key.split("."), val)

        # Write temporary config for this run
        tmp_path = Path(base_config.get("output_dir", "results")) / f"_sweep_run_{i}.yaml"
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp_path, "w") as f:
            yaml.dump(run_cfg, f)

        try:
            reporter = run_pipeline(str(tmp_path))
            # Merge new runs into sweep reporter
            for run in reporter.runs:
                sweep_reporter.add_run(run)
        except Exception as e:
            logger.error("Sweep run %d failed: %s", i + 1, e, exc_info=True)
        finally:
            tmp_path.unlink(missing_ok=True)

    # Save consolidated sweep results
    sweep_reporter.save_json("sweep_results")
    sweep_reporter.save_csv("sweep_results")
    sweep_reporter.save_markdown("sweep_accuracy_drop_report")
    sweep_reporter.print_summary()

    return sweep_reporter


def _set_nested(d: dict, keys: List[str], value: Any) -> None:
    """Set a nested dict value given a list of key segments."""
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def main():
    parser = argparse.ArgumentParser(description="LLM PTQ Sweep Runner")
    parser.add_argument("--config", required=True, help="Path to sweep YAML config.")
    args = parser.parse_args()
    run_sweep(args.config)


if __name__ == "__main__":
    main()

