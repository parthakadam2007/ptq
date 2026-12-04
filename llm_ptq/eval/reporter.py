"""
EvalReporter: Aggregate evaluation results into structured reports.

Produces:
  - JSON result files per run
  - Markdown accuracy-drop tables
  - CSV for downstream analysis / plotting
"""

from __future__ import annotations

import json
import csv
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    """Holds all metrics for one quantization variant."""

    # Identity
    method: str
    bits: int
    group_size: int
    sym: bool
    act_order: bool
    calib_source: str
    n_calib_samples: int
    model_id: str

    # Perplexity
    perplexity: Optional[float] = None
    perplexity_delta: Optional[float] = None   # vs FP16 baseline

    # Zero-shot tasks {task_name: accuracy}
    task_accuracies: Dict[str, float] = field(default_factory=dict)
    task_accuracy_deltas: Dict[str, float] = field(default_factory=dict)  # vs FP16

    # Memory & size
    weight_memory_mb: Optional[float] = None
    peak_inference_mb: Optional[float] = None
    model_size_mb: Optional[float] = None
    compression_ratio: Optional[float] = None

    # Speed
    tokens_per_second: Optional[float] = None
    latency_first_token_ms: Optional[float] = None

    # Timing
    quantization_time_s: Optional[float] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class EvalReporter:
    """
    Collect RunResult objects and emit reports.

    Args:
        output_dir: Directory where all reports are written.
    """

    def __init__(self, output_dir: str = "results") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.runs: List[RunResult] = []
        self._fp16_baseline: Optional[RunResult] = None

    def add_run(self, result: RunResult, is_baseline: bool = False) -> None:
        """Add a RunResult; optionally mark it as the FP16 baseline."""
        self.runs.append(result)
        if is_baseline:
            self._fp16_baseline = result
            logger.info("FP16 baseline recorded: ppl=%.4f", result.perplexity or -1)
        self._compute_deltas(result)

    def _compute_deltas(self, result: RunResult) -> None:
        """Fill in delta fields relative to the FP16 baseline."""
        if self._fp16_baseline is None:
            return
        b = self._fp16_baseline
        if result.perplexity is not None and b.perplexity is not None:
            result.perplexity_delta = result.perplexity - b.perplexity
        for task, acc in result.task_accuracies.items():
            base_acc = b.task_accuracies.get(task)
            if base_acc is not None:
                result.task_accuracy_deltas[task] = acc - base_acc

    def save_json(self, name: str = "results") -> Path:
        """Save all run results as JSON."""
        out = self.output_dir / f"{name}.json"
        data = [asdict(r) for r in self.runs]
        with open(out, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Saved JSON results to %s", out)
        return out

    def save_csv(self, name: str = "results") -> Path:
        """Save flat CSV table of all runs."""
        if not self.runs:
            raise ValueError("No runs to report.")

        out = self.output_dir / f"{name}.csv"
        all_tasks = sorted({t for r in self.runs for t in r.task_accuracies})

        fieldnames = [
            "method", "bits", "group_size", "sym", "act_order",
            "calib_source", "n_calib_samples", "model_id",
            "perplexity", "perplexity_delta",
            *[f"acc_{t}" for t in all_tasks],
            *[f"delta_{t}" for t in all_tasks],
            "weight_memory_mb", "peak_inference_mb", "model_size_mb",
            "compression_ratio", "tokens_per_second",
            "latency_first_token_ms", "quantization_time_s", "timestamp",
        ]

        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in self.runs:
                row = asdict(r)
                for t in all_tasks:
                    row[f"acc_{t}"] = r.task_accuracies.get(t, "")
                    row[f"delta_{t}"] = r.task_accuracy_deltas.get(t, "")
                writer.writerow(row)

        logger.info("Saved CSV results to %s", out)
        return out

    def save_markdown(self, name: str = "accuracy_drop_report") -> Path:
        """Emit a Markdown accuracy-drop table for the report."""
        out = self.output_dir / f"{name}.md"
        all_tasks = sorted({t for r in self.runs for t in r.task_accuracies})

        lines = [
            "# PTQ Accuracy-Drop Report",
            f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
            "",
            "## Summary Table",
            "",
        ]

        # Table header
        header = "| Method | Bits | Group | PPL | ΔPPL | " + \
                 " | ".join(f"{t[:10]} | Δ{t[:9]}" for t in all_tasks) + \
                 " | Compress | Tok/s | VRAM (MB) |"
        sep = "| " + " | ".join(["---"] * (6 + 2 * len(all_tasks) + 3)) + " |"
        lines += [header, sep]

        for r in self.runs:
            ppl = f"{r.perplexity:.2f}" if r.perplexity else "—"
            dppl = f"{r.perplexity_delta:+.2f}" if r.perplexity_delta else "—"
            task_cols = ""
            for t in all_tasks:
                acc = r.task_accuracies.get(t)
                delta = r.task_accuracy_deltas.get(t)
                task_cols += f" {acc*100:.1f}% | {delta*100:+.1f}% |" if acc is not None else " — | — |"
            cr = f"{r.compression_ratio:.2f}×" if r.compression_ratio else "—"
            tps = f"{r.tokens_per_second:.0f}" if r.tokens_per_second else "—"
            vram = f"{r.peak_inference_mb:.0f}" if r.peak_inference_mb else "—"
            sym_str = "S" if r.sym else "A"
            row = (
                f"| {r.method} | {r.bits}b | "
                f"g{r.group_size}({sym_str}) | {ppl} | {dppl} |"
                f"{task_cols} {cr} | {tps} | {vram} |"
            )
            lines.append(row)

        lines += [
            "",
            "## Notes",
            "- PPL = WikiText-2 test perplexity (lower is better).",
            "- ΔPPL = perplexity minus FP16 baseline (positive = worse).",
            "- Accuracy and Δ are for 0-shot evaluations via lm-evaluation-harness.",
            "- Compression ratio includes scales and zero-points.",
            "- Tok/s = autoregressive decode tokens per second.",
            "- VRAM = peak GPU memory during inference (MB).",
            "- S = symmetric, A = asymmetric quantization.",
        ]

        out.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Saved Markdown report to %s", out)
        return out

    def print_summary(self) -> None:
        """Print a compact summary table to stdout."""
        print(f"\n{'Method':<15} {'Bits':>4} {'Group':>6} {'PPL':>8} {'ΔPPL':>7} {'Compress':>9} {'Tok/s':>7}")
        print("-" * 65)
        for r in self.runs:
            ppl = f"{r.perplexity:.2f}" if r.perplexity else "—"
            dppl = f"{r.perplexity_delta:+.2f}" if r.perplexity_delta else "—"
            cr = f"{r.compression_ratio:.2f}×" if r.compression_ratio else "—"
            tps = f"{r.tokens_per_second:.0f}" if r.tokens_per_second else "—"
            print(f"{r.method:<15} {r.bits:>4} {r.group_size:>6} {ppl:>8} {dppl:>7} {cr:>9} {tps:>7}")

